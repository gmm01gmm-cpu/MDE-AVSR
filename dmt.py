import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
from tqdm import tqdm
import numpy as np
import time
import cv2
import random
import warnings
import string
import editdistance
from pathlib import Path
import torch.nn.functional as F
from itertools import groupby
import torchaudio
import torchaudio.transforms as T
import librosa
import soundfile as sf
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')

# 导入模型
from models.edgenext import edgenext_xx_small
from models.repvit import repvit_m0_9
from models.dilateformer import dilateformer_tiny


# ==================== 配置参数 ====================
class Config:
    # 数据集路径
    data_dir = "./lrs2_v1/mvlrs_v1/main"

    # 训练参数
    batch_size = 2
    num_workers = 2
    num_epochs = 100
    learning_rate = 1e-4
    weight_decay = 1e-4

    # 视频参数
    frame_size = 112
    max_frames = 300
    sample_rate = 1

    # 音频参数
    audio_sample_rate = 16000
    max_audio_duration = 10  # 秒
    n_mels = 80

    # 模型选择
    video_backbone = 'edgenext'  # 'edgenext', 'repvit', 'dilateformer'
    audio_backbone = 'mamba'  # 'mamba'

    # 融合参数
    fusion_method = 'attention'  # 'concat', 'attention', 'add'
    hidden_dim = 512

    # 字符集
    chars = ['<blank>'] + list(string.ascii_lowercase) + [' ', "'"]
    char_map = {ch: i for i, ch in enumerate(chars)}
    inv_char_map = {v: k for k, v in char_map.items()}
    vocab_size = len(chars)
    blank_index = 0

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 保存路径
    save_dir = "./checkpoints_multimodal"
    os.makedirs(save_dir, exist_ok=True)


# ==================== 工具函数 ====================
def set_seed(seed=42):
    """固定随机种子确保结果可复现"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================== 数据集类 ====================
class MultiModalDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None, audio_transform=None):
        self.data_dir = Path(data_dir)
        self.split = split
        self.video_transform = transform
        self.audio_transform = audio_transform
        self.samples = []

        # 收集所有样本对
        for folder in self.data_dir.iterdir():
            if folder.is_dir() and folder.name.isdigit():
                for mp4_file in folder.glob("*.mp4"):
                    txt_file = mp4_file.with_suffix('.txt')
                    wav_file = mp4_file.with_suffix('.wav')

                    # 检查WAV文件是否存在
                    if txt_file.exists() and wav_file.exists():
                        self.samples.append((str(mp4_file), str(wav_file), str(txt_file)))


        random.shuffle(self.samples)
        n_total = len(self.samples)
        train_end = int(n_total * 0.8)
        val_end = int(n_total * 0.9)
        if split == 'train':
            self.samples = self.samples[:train_end]
        elif split == 'val':
            self.samples = self.samples[train_end:val_end]
        elif split == 'test':
            self.samples = self.samples[val_end:]
        else:
            raise ValueError(f"Unknown split: {split}")

        print(f"{split} set: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def extract_frames(self, video_path):
        """从视频中提取帧"""
        frames = []
        cap = cv2.VideoCapture(video_path)

        frame_count = 0
        while len(frames) < Config.max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % Config.sample_rate == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # 裁剪人脸区域
                h, w = frame.shape[:2]
                crop_size = min(h, w)
                start_h = (h - crop_size) // 2
                start_w = (w - crop_size) // 2
                frame = frame[start_h:start_h + crop_size, start_w:start_w + crop_size]

                frame = cv2.resize(frame, (Config.frame_size, Config.frame_size))

                if self.video_transform:
                    frame = self.video_transform(Image.fromarray(frame))

                frames.append(frame)

            frame_count += 1

        cap.release()

        # 如果帧数不足，用零填充
        while len(frames) < Config.max_frames:
            frames.append(torch.zeros(3, Config.frame_size, Config.frame_size))

        return torch.stack(frames)  # [T, C, H, W]

    def extract_audio_features(self, wav_path):
        """直接从WAV文件提取音频特征"""
        if not os.path.exists(wav_path):
            print(f"⚠️ WAV文件不存在: {wav_path}")
            return torch.zeros(Config.max_frames, Config.n_mels)

        try:
            # 加载音频
            waveform, sr = librosa.load(wav_path, sr=Config.audio_sample_rate, mono=True)
            waveform = torch.tensor(waveform).unsqueeze(0)

            # 限制时长
            max_samples = Config.audio_sample_rate * Config.max_audio_duration
            if waveform.shape[1] > max_samples:
                waveform = waveform[:, :max_samples]

            # 转换为梅尔频谱图
            mel_transform = T.MelSpectrogram(
                sample_rate=Config.audio_sample_rate,
                n_fft=400,
                win_length=400,
                hop_length=160,
                n_mels=Config.n_mels,
                power=2.0
            )

            mel_spec = mel_transform(waveform)
            mel_spec = torch.log(mel_spec + 1e-6)

            # 归一化
            mean = mel_spec.mean()
            std = mel_spec.std()
            mel_spec = (mel_spec - mean) / (std + 1e-6)

            # 调整时间维度以匹配视频帧数
            mel_spec = mel_spec.squeeze(0).transpose(0, 1)  # [T, n_mels]

            # 如果音频特征长度超过视频帧数，截断
            if mel_spec.shape[0] > Config.max_frames:
                mel_spec = mel_spec[:Config.max_frames]
            # 如果不足，填充
            elif mel_spec.shape[0] < Config.max_frames:
                padding = torch.zeros(Config.max_frames - mel_spec.shape[0], Config.n_mels)
                mel_spec = torch.cat([mel_spec, padding], dim=0)

            return mel_spec

        except Exception as e:
            print(f"⚠️ 加载音频失败 {wav_path}: {e}")
            return torch.zeros(Config.max_frames, Config.n_mels)

    def text_to_sequence(self, text):
        """将文本转换为字符索引序列"""
        text = text.upper().strip()
        sequence = []

        for char in text:
            if char in Config.char_map:
                sequence.append(Config.char_map[char])
            elif char == "'":
                sequence.append(Config.char_map["'"])
            elif char == " ":
                sequence.append(Config.char_map[" "])

        return torch.tensor(sequence, dtype=torch.long)

    def __getitem__(self, idx):
        video_path, wav_path, txt_path = self.samples[idx]

        # 提取视频帧
        video_frames = self.extract_frames(video_path)

        # 提取音频特征（直接从WAV文件）
        audio_features = self.extract_audio_features(wav_path)

        # 读取文本标签
        with open(txt_path, 'r') as f:
            lines = f.readlines()
            text = ""
            for line in lines:
                if line.startswith('Text:'):
                    text = line.replace('Text:', '').strip()
                    break

        # 转换为序列
        target_seq = self.text_to_sequence(text)

        return video_frames, audio_features, target_seq, len(target_seq), text


# ==================== 数据整理函数 ====================
def collate_fn(batch):
    """自定义collate函数处理变长序列"""
    videos, audios, targets, target_lengths, texts = zip(*batch)

    # 堆叠视频帧 [B, T, C, H, W]
    videos = torch.stack(videos)

    # 堆叠音频特征 [B, T, n_mels]
    audios = torch.stack(audios)

    # 拼接目标序列
    targets = torch.cat(targets)

    # 转换为tensor
    target_lengths = torch.tensor(target_lengths, dtype=torch.long)

    return videos, audios, targets, target_lengths, texts


# ==================== 模型组件 ====================
class VideoEncoder(nn.Module):
    def __init__(self, backbone_type='edgenext'):
        super().__init__()
        self.backbone_type = backbone_type

        # 选择骨干网络
        if backbone_type == 'edgenext':
            self.backbone = edgenext_xx_small(classifier_dropout=0.0)
            feature_dim = 1000
        elif backbone_type == 'repvit':
            self.backbone = repvit_m0_9()
            feature_dim = 1000
        elif backbone_type == 'dilateformer':
            self.backbone = dilateformer_tiny()
            feature_dim = 1000
        else:
            raise ValueError(f"Unknown backbone type: {backbone_type}")

        self.feature_dim = feature_dim

    def forward(self, x):
        """
        x: [B, T, C, H, W]
        """
        B, T, C, H, W = x.shape

        # 重塑为 [B*T, C, H, W]
        x = x.view(B * T, C, H, W)

        # 提取特征
        features = self.backbone(x)  # [B*T, feature_dim]

        # 重塑回 [B, T, feature_dim]
        features = features.view(B, T, -1)

        return features


class AudioEncoder(nn.Module):
    def __init__(self, input_size=80, hidden_size=256, num_layers=6):
        super().__init__()

        # Mamba配置
        from modelss import MambaConfig, MambaModel

        mamba_config = MambaConfig(
            d_model=hidden_size,
            n_layers=num_layers,
            dt_rank='auto',
            d_state=16,
            expand_factor=2,
            d_conv=4,
            bias=False,
            conv_bias=True,
            pscan=False
        )

        # 输入投影层
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Dropout(0.2)
        )

        # Mamba序列建模
        self.mamba = MambaModel(mamba_config)

        self.hidden_size = hidden_size

    def forward(self, x):
        """
        x: [B, T, n_mels]
        """
        # 输入投影
        x = self.input_projection(x)

        # Mamba编码
        x = self.mamba(x)

        return x


class FusionModule(nn.Module):
    def __init__(self, video_dim, audio_dim, fusion_method='concat', hidden_dim=512):
        super().__init__()
        self.fusion_method = fusion_method

        if fusion_method == 'concat':
            self.fusion = nn.Sequential(
                nn.Linear(video_dim + audio_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.3)
            )
        elif fusion_method == 'attention':

            self.audio_proj = nn.Linear(audio_dim, video_dim)
            self.attention = nn.MultiheadAttention(
                embed_dim=video_dim,
                num_heads=8,
                dropout=0.1,
                batch_first=False   # 保持与 transpose 一致
            )
            self.fusion = nn.Sequential(
                nn.Linear(video_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.3)
            )
        elif fusion_method == 'add':
            self.fusion = nn.Sequential(
                nn.Linear(video_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.3)
            )
            if video_dim != audio_dim:
                self.audio_proj = nn.Linear(audio_dim, video_dim)

    def forward(self, video_features, audio_features):
        """
        video_features: [B, T, video_dim]
        audio_features: [B, T, audio_dim]
        """
        if self.fusion_method == 'concat':
            fused = torch.cat([video_features, audio_features], dim=-1)
            fused = self.fusion(fused)
        elif self.fusion_method == 'attention':
            # 投影音频特征到 video_dim
            audio_features = self.audio_proj(audio_features)  # [B, T, video_dim]
            # 转置为 (T, B, D)
            video_features_t = video_features.transpose(0, 1)
            audio_features_t = audio_features.transpose(0, 1)
            attn_output, _ = self.attention(
                query=video_features_t,
                key=audio_features_t,
                value=audio_features_t
            )
            fused = attn_output.transpose(0, 1)  # [B, T, D]
            fused = self.fusion(fused)
        elif self.fusion_method == 'add':
            if hasattr(self, 'audio_proj'):
                audio_features = self.audio_proj(audio_features)
            fused = video_features + audio_features
            fused = self.fusion(fused)

        return fused


class MultiModalASRModel(nn.Module):
    def __init__(self,
                 video_backbone='edgenext',
                 audio_hidden_size=256,
                 audio_num_layers=6,
                 fusion_method='attention',
                 hidden_dim=512,
                 vocab_size=29,
                 num_lstm_layers=2):
        super().__init__()

        # 视频编码器
        self.video_encoder = VideoEncoder(video_backbone)
        video_dim = self.video_encoder.feature_dim

        # 音频编码器
        self.audio_encoder = AudioEncoder(
            input_size=Config.n_mels,
            hidden_size=audio_hidden_size,
            num_layers=audio_num_layers
        )
        audio_dim = audio_hidden_size

        # 融合模块
        self.fusion = FusionModule(
            video_dim=video_dim,
            audio_dim=audio_dim,
            fusion_method=fusion_method,
            hidden_dim=hidden_dim
        )

        # 时序建模
        self.temporal_encoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        # 投影层
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, vocab_size)
        )

    def forward(self, video_input, audio_input):
        """
        video_input: [B, T, C, H, W]
        audio_input: [B, T, n_mels]
        """
        # 编码视频特征
        video_features = self.video_encoder(video_input)  # [B, T, video_dim]

        # 编码音频特征
        audio_features = self.audio_encoder(audio_input)  # [B, T, audio_dim]

        # 融合特征
        fused_features = self.fusion(video_features, audio_features)  # [B, T, hidden_dim]

        # 时序建模
        temporal_features, _ = self.temporal_encoder(fused_features)  # [B, T, hidden_dim*2]

        # 投影到字符空间
        logits = self.projection(temporal_features)  # [B, T, vocab_size]

        # 转置为 [T, B, vocab_size] 用于CTC损失
        logits = logits.transpose(0, 1)

        return logits


# ==================== 解码和评估函数 ====================
def decode_predictions(logits, blank_index=0):
    """贪婪解码"""
    T, B, V = logits.shape
    predictions = []

    for b in range(B):
        pred = logits[:, b, :].argmax(dim=-1)
        decoded = []
        last_char = None
        for p in pred:
            p = p.item()
            if p != blank_index and p != last_char:
                decoded.append(p)
            last_char = p
        predictions.append(decoded)

    return predictions


def calculate_wer(hypotheses, references):
    """计算词错误率"""
    total_wer = 0
    total_words = 0

    for hyp, ref in zip(hypotheses, references):
        hyp_text = ''.join([Config.inv_char_map[idx] for idx in hyp if idx in Config.inv_char_map])
        ref_text = ref.upper()

        hyp_words = hyp_text.split()
        ref_words = ref_text.split()

        if len(ref_words) == 0:
            continue

        distance = editdistance.eval(hyp_words, ref_words)
        total_wer += distance
        total_words += len(ref_words)

    return total_wer / total_words if total_words > 0 else 0


def calculate_cer(hypotheses, references):
    """计算字符错误率"""
    total_cer = 0
    total_chars = 0

    for hyp, ref in zip(hypotheses, references):
        hyp_text = ''.join([Config.inv_char_map[idx] for idx in hyp if idx in Config.inv_char_map])
        ref_text = ref.upper()

        if len(ref_text) == 0:
            continue

        distance = editdistance.eval(hyp_text, ref_text)
        total_cer += distance
        total_chars += len(ref_text)

    return total_cer / total_chars if total_chars > 0 else 0


# ==================== 训练和验证函数 ====================
def train_model(model, dataloaders, criterion, optimizer, scheduler=None):
    device = Config.device
    history = defaultdict(list)
    best_wer = float('inf')
    best_model_path = os.path.join(Config.save_dir, f'best_multimodal_model.pth')

    for epoch in range(Config.num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_wer = 0.0
        train_cer = 0.0
        num_batches = 0

        with tqdm(dataloaders['train'], desc=f'Epoch {epoch + 1}/{Config.num_epochs} [Train]') as pbar:
            for videos, audios, targets, target_lengths, texts in pbar:
                videos = videos.to(device)
                audios = audios.to(device)
                targets = targets.to(device)
                target_lengths = target_lengths.to(device)

                optimizer.zero_grad()

                # 前向传播
                logits = model(videos, audios)

                # 计算输入长度
                input_lengths = torch.full((videos.size(0),), logits.size(0), dtype=torch.long).to(device)

                # CTC损失
                loss = criterion(logits, targets, input_lengths, target_lengths)

                # 反向传播
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

                # 计算指标
                train_loss += loss.item()

                # 解码并计算WER/CER
                with torch.no_grad():
                    predictions = decode_predictions(logits)
                    wer = calculate_wer(predictions, texts)
                    cer = calculate_cer(predictions, texts)
                    train_wer += wer
                    train_cer += cer

                num_batches += 1

                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'WER': f'{wer:.4f}',
                    'CER': f'{cer:.4f}'
                })

        # 计算平均指标
        avg_train_loss = train_loss / num_batches
        avg_train_wer = train_wer / num_batches
        avg_train_cer = train_cer / num_batches

        history['train_loss'].append(avg_train_loss)
        history['train_wer'].append(avg_train_wer)
        history['train_cer'].append(avg_train_cer)

        # 验证阶段
        val_loss, val_wer, val_cer = validate_model(model, dataloaders['val'], criterion)

        # 测试阶段
        test_loss, test_wer, test_cer = validate_model(model, dataloaders['test'], criterion)
        history['test_loss'].append(test_loss)
        history['test_wer'].append(test_wer)
        history['test_cer'].append(test_cer)

        # 更新学习率
        if scheduler is not None:
            scheduler.step(val_wer)

        print(f"\nEpoch {epoch + 1}: "
              f"Train Loss={avg_train_loss:.4f}, Train WER={avg_train_wer:.4f}, Train CER={avg_train_cer:.4f} | "
              f"Test Loss={test_loss:.4f}, Test WER={test_wer:.4f}, Test CER={test_cer:.4f}")

        # 保存最佳模型
        if val_wer < best_wer:
            best_wer = val_wer
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'wer': val_wer,
                'cer': val_cer,
            }, best_model_path)
            print(f"✓ Saved best model with validation WER: {best_wer:.4f}")

    return history


def validate_model(model, dataloader, criterion):
    device = Config.device
    model.eval()

    total_loss = 0
    total_wer = 0
    total_cer = 0
    num_batches = 0

    with torch.no_grad():
        for videos, audios, targets, target_lengths, texts in tqdm(dataloader, desc='Validation'):
            videos = videos.to(device)
            audios = audios.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            # 前向传播
            logits = model(videos, audios)

            # 计算输入长度
            input_lengths = torch.full((videos.size(0),), logits.size(0), dtype=torch.long).to(device)

            # CTC损失
            loss = criterion(logits, targets, input_lengths, target_lengths)

            # 解码并计算WER/CER
            predictions = decode_predictions(logits)
            wer = calculate_wer(predictions, texts)
            cer = calculate_cer(predictions, texts)

            total_loss += loss.item()
            total_wer += wer
            total_cer += cer
            num_batches += 1

    return total_loss / num_batches, total_wer / num_batches, total_cer / num_batches


# ==================== 结果保存函数 ====================
def save_results(history, model_name='multimodal'):
    """保存实验结果"""
    results_dir = os.path.join(Config.save_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # 绘制曲线
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 损失曲线
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['test_loss'], label='Test Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Test Loss', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # WER曲线
    axes[1].plot(history['train_wer'], label='Train WER', linewidth=2)
    axes[1].plot(history['test_wer'], label='Test WER', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('WER', fontsize=12)
    axes[1].set_title('Word Error Rate', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    # CER曲线
    axes[2].plot(history['train_cer'], label='Train CER', linewidth=2)
    axes[2].plot(history['test_cer'], label='Test CER', linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('CER', fontsize=12)
    axes[2].set_title('Character Error Rate', fontsize=14)
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(results_dir, f'training_curves_{model_name}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    # 保存CSV
    csv_path = os.path.join(results_dir, f'training_data_{model_name}.csv')
    epochs = list(range(1, len(history['train_loss']) + 1))

    with open(csv_path, 'w') as f:
        f.write('Epoch,Train_Loss,Test_Loss,Train_WER,Test_WER,Train_CER,Test_CER\n')
        for i in epochs:
            row = [
                str(i),
                f"{history['train_loss'][i - 1]:.6f}",
                f"{history['test_loss'][i - 1]:.6f}",
                f"{history['train_wer'][i - 1]:.6f}",
                f"{history['test_wer'][i - 1]:.6f}",
                f"{history['train_cer'][i - 1]:.6f}",
                f"{history['test_cer'][i - 1]:.6f}"
            ]
            f.write(','.join(row) + '\n')

    print(f"\n✓ Results saved to {results_dir}/")
    print(f"  - Plot: {plot_path}")
    print(f"  - CSV data: {csv_path}")
    print(f"✓ Best Test WER: {min(history['test_wer']):.4f}")
    print(f"✓ Best Test CER: {min(history['test_cer']):.4f}")

    return plot_path, csv_path


# ==================== 主函数 ====================
def main():
    set_seed(42)

    # 数据预处理
    video_train_transform = transforms.Compose([
        transforms.Resize((Config.frame_size, Config.frame_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    video_test_transform = transforms.Compose([
        transforms.Resize((Config.frame_size, Config.frame_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 准备数据集
    print("Loading datasets...")
    train_dataset = MultiModalDataset(
        Config.data_dir,
        split='train',
        transform=video_train_transform
    )
    val_dataset = MultiModalDataset(
        Config.data_dir,
        split='val',
        transform=video_test_transform
    )
    test_dataset = MultiModalDataset(
        Config.data_dir,
        split='test',
        transform=video_test_transform
    )

    dataloaders = {
        'train': DataLoader(
            train_dataset,
            batch_size=Config.batch_size,
            shuffle=True,
            num_workers=Config.num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        ),
        'val': DataLoader(
            val_dataset,
            batch_size=Config.batch_size,
            shuffle=False,
            num_workers=Config.num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        ),
        'test': DataLoader(
            test_dataset,
            batch_size=Config.batch_size,
            shuffle=False,
            num_workers=Config.num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )
    }

    # 初始化模型
    print(f"\nInitializing multimodal model...")
    print(f"Video backbone: {Config.video_backbone}")
    print(f"Audio backbone: {Config.audio_backbone}")
    print(f"Fusion method: {Config.fusion_method}")

    model = MultiModalASRModel(
        video_backbone=Config.video_backbone,
        audio_hidden_size=256,
        audio_num_layers=6,
        fusion_method=Config.fusion_method,
        hidden_dim=Config.hidden_dim,
        vocab_size=Config.vocab_size,
        num_lstm_layers=2
    ).to(Config.device)

    # 打印模型参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # 损失函数和优化器
    criterion = nn.CTCLoss(blank=Config.blank_index, zero_infinity=True)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=Config.learning_rate,
        weight_decay=Config.weight_decay
    )

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )

    # 训练模型
    print("\nStarting training...")
    history = train_model(model, dataloaders, criterion, optimizer, scheduler)

    # 加载验证集最优模型，在测试集上做最终评估
    best_model_path = os.path.join(Config.save_dir, f'best_multimodal_model.pth')
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=Config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"\nLoaded best model from epoch {checkpoint['epoch']+1} (validation WER: {checkpoint['wer']:.4f})")
        final_test_loss, final_test_wer, final_test_cer = validate_model(model, dataloaders['test'], criterion)
        print(f"Final test results with best model:")
        print(f"  Test Loss: {final_test_loss:.4f}")
        print(f"  Test WER:  {final_test_wer:.4f}")
        print(f"  Test CER:  {final_test_cer:.4f}")

    # 保存结果
    print("\nSaving results...")
    save_results(history, 'multimodal')

    # 保存最终模型
    final_model_path = os.path.join(Config.save_dir, 'final_multimodal_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history,
        'config': {
            'video_backbone': Config.video_backbone,
            'audio_backbone': Config.audio_backbone,
            'fusion_method': Config.fusion_method,
            'frame_size': Config.frame_size,
            'max_frames': Config.max_frames,
            'vocab_size': Config.vocab_size
        }
    }, final_model_path)

    print(f"\n✓ Training completed!")
    print(f"✓ Final model saved to: {final_model_path}")


if __name__ == '__main__':
    main()