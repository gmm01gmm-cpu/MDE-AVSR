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
warnings.filterwarnings('ignore')

from models.edgenext import edgenext_xx_small
from models.repvit import repvit_m0_9
from models.dilateformer import dilateformer_tiny


# 配置参数
class Config:
    # 数据集路径
    data_dir = "./lrs2_v1/mvlrs_v1/main"

    # 训练参数
    batch_size = 2
    num_workers = 2
    num_epochs = 150
    learning_rate = 1e-4
    weight_decay = 1e-4

    # 视频参数
    frame_size = 112
    max_frames = 300
    sample_rate = 1

    # 模型选择: 'edgenext', 'repvit', 'dilateformer'
    backbone_type = 'edgenext'

    # 字符集
    chars = ['<blank>'] + list(string.ascii_lowercase) + [' ', "'"]
    char_map = {ch: i for i, ch in enumerate(chars)}
    inv_char_map = {v: k for k, v in char_map.items()}
    vocab_size = len(chars)
    blank_index = 0

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 保存路径
    save_dir = "./checkpoints"
    os.makedirs(save_dir, exist_ok=True)


def set_seed(seed=42):
    """固定随机种子确保结果可复现"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class VideoDataset(Dataset):
    _all_samples = None  # 类变量，缓存所有样本（只扫描一次）

    def __init__(self, data_dir, split='train', transform=None):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform


        if VideoDataset._all_samples is None:
            all_samples = []
            for folder in self.data_dir.iterdir():
                if folder.is_dir():
                    for mp4_file in folder.glob("*.mp4"):
                        txt_file = mp4_file.with_suffix('.txt')
                        if txt_file.exists():
                            all_samples.append((str(mp4_file), str(txt_file)))

            random.Random(42).shuffle(all_samples)
            VideoDataset._all_samples = all_samples

        total = len(VideoDataset._all_samples)
        train_end = int(total * 0.8)
        val_end = int(total * 0.9)

        if split == 'train':
            self.samples = VideoDataset._all_samples[:train_end]
        elif split == 'val':
            self.samples = VideoDataset._all_samples[train_end:val_end]
        elif split == 'test':
            self.samples = VideoDataset._all_samples[val_end:]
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

            # 采样策略
            if frame_count % Config.sample_rate == 0:
                # 转换为RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # 裁剪人脸区域（简单中心裁剪）
                h, w = frame.shape[:2]
                crop_size = min(h, w)
                start_h = (h - crop_size) // 2
                start_w = (w - crop_size) // 2
                frame = frame[start_h:start_h + crop_size, start_w:start_w + crop_size]

                # 调整尺寸
                frame = cv2.resize(frame, (Config.frame_size, Config.frame_size))

                if self.transform:
                    frame = self.transform(Image.fromarray(frame))

                frames.append(frame)

            frame_count += 1

        cap.release()

        # 如果帧数不足，用零填充
        while len(frames) < Config.max_frames:
            frames.append(torch.zeros(3, Config.frame_size, Config.frame_size))

        return torch.stack(frames)  # [T, C, H, W]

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
        video_path, txt_path = self.samples[idx]

        # 提取视频帧
        frames = self.extract_frames(video_path)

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

        return frames, target_seq, len(target_seq), text


def collate_fn(batch):
    """自定义collate函数处理变长序列"""
    frames, targets, target_lengths, texts = zip(*batch)

    # 堆叠帧 [B, T, C, H, W]
    frames = torch.stack(frames)

    # 拼接目标序列
    targets = torch.cat(targets)

    # 转换为tensor
    target_lengths = torch.tensor(target_lengths, dtype=torch.long)

    return frames, targets, target_lengths, texts


class VisualSpeechRecognitionModel(nn.Module):
    def __init__(self, backbone_type='edgenext', hidden_dim=512, num_layers=2):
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

        # 时序建模层
        self.temporal_encoder = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        # 投影层
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, Config.vocab_size)
        )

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

        # 时序编码
        temporal_features, _ = self.temporal_encoder(features)

        # 投影到字符空间
        logits = self.projection(temporal_features)  # [B, T, vocab_size]

        # 转置为 [T, B, vocab_size] 用于CTC损失
        logits = logits.transpose(0, 1)

        return logits


def decode_predictions(logits, blank_index=0):
    """贪婪解码"""
    # logits: [T, B, vocab_size]
    T, B, V = logits.shape
    predictions = []

    for b in range(B):
        # 获取每个时间步的预测
        pred = logits[:, b, :].argmax(dim=-1)  # [T]

        # 移除连续重复和空白符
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
        # 将索引转换为单词
        hyp_text = ''.join([Config.inv_char_map[idx] for idx in hyp if idx in Config.inv_char_map])
        ref_text = ref.upper()

        # 分词
        hyp_words = hyp_text.split()
        ref_words = ref_text.split()

        # 计算编辑距离
        distance = editdistance.eval(hyp_words, ref_words)

        total_wer += distance
        total_words += len(ref_words)

    return total_wer / total_words if total_words > 0 else 0


def calculate_cer(hypotheses, references):
    """计算字符错误率"""
    total_cer = 0
    total_chars = 0

    for hyp, ref in zip(hypotheses, references):
        # 将索引转换为字符串
        hyp_text = ''.join([Config.inv_char_map[idx] for idx in hyp if idx in Config.inv_char_map])
        ref_text = ref.upper()

        # 计算编辑距离
        distance = editdistance.eval(hyp_text, ref_text)

        total_cer += distance
        total_chars += len(ref_text)

    return total_cer / total_chars if total_chars > 0 else 0


def train_model(model, dataloaders, criterion, optimizer, scheduler=None):
    device = Config.device
    history = defaultdict(list)
    best_wer = float('inf')
    best_model_path = os.path.join(Config.save_dir, f'best_{Config.backbone_type}_model.pth')

    for epoch in range(Config.num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_wer = 0.0
        train_cer = 0.0
        num_batches = 0

        with tqdm(dataloaders['train'], desc=f'Epoch {epoch + 1}/{Config.num_epochs} [Train]') as pbar:
            for frames, targets, target_lengths, texts in pbar:
                frames = frames.to(device)
                targets = targets.to(device)
                target_lengths = target_lengths.to(device)

                optimizer.zero_grad()

                # 前向传播
                logits = model(frames)

                # 计算输入长度（所有时间步）
                input_lengths = torch.full((frames.size(0),), logits.size(0), dtype=torch.long).to(device)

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
        for frames, targets, target_lengths, texts in tqdm(dataloader, desc='Validation'):
            frames = frames.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            # 前向传播
            logits = model(frames)

            # 计算输入长度
            input_lengths = torch.full((frames.size(0),), logits.size(0), dtype=torch.long).to(device)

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


def save_results(history, model_name='repvit'):
    """保存实验结果：曲线图和CSV数据"""
    # 创建保存目录
    results_dir = os.path.join(Config.save_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # 1. 绘制三个子图在一个图片中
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

    # 2. 保存数据到CSV文件
    csv_path = os.path.join(results_dir, f'training_data_{model_name}.csv')

    # 准备CSV数据
    epochs = list(range(1, len(history['train_loss']) + 1))

    # 写入CSV文件
    with open(csv_path, 'w') as f:
        # 写入表头
        f.write('Epoch,Train_Loss,Test_Loss,Train_WER,Test_WER,Train_CER,Test_CER\n')

        # 写入每一行的数据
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


def main():
    set_seed(42)

    # 数据预处理
    train_transform = transforms.Compose([
        transforms.Resize((Config.frame_size, Config.frame_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((Config.frame_size, Config.frame_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 准备数据集
    print("Loading datasets...")
    train_dataset = VideoDataset(Config.data_dir, split='train', transform=train_transform)
    val_dataset   = VideoDataset(Config.data_dir, split='val',   transform=test_transform)
    test_dataset  = VideoDataset(Config.data_dir, split='test',  transform=test_transform)

    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=Config.batch_size,
                            shuffle=True, num_workers=Config.num_workers,
                            collate_fn=collate_fn, pin_memory=True),
        'val':   DataLoader(val_dataset,   batch_size=Config.batch_size,
                            shuffle=False, num_workers=Config.num_workers,
                            collate_fn=collate_fn, pin_memory=True),
        'test':  DataLoader(test_dataset,  batch_size=Config.batch_size,
                            shuffle=False, num_workers=Config.num_workers,
                            collate_fn=collate_fn, pin_memory=True)
    }

    # 初始化模型
    print(f"\nInitializing {Config.backbone_type} model...")
    model = VisualSpeechRecognitionModel(backbone_type=Config.backbone_type).to(Config.device)

    # 打印模型参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # 损失函数和优化器
    criterion = nn.CTCLoss(blank=Config.blank_index, zero_infinity=True)
    optimizer = optim.AdamW(model.parameters(),
                            lr=Config.learning_rate,
                            weight_decay=Config.weight_decay)

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )

    # 训练模型
    print("\nStarting training...")
    history = train_model(model, dataloaders, criterion, optimizer, scheduler)

    # 保存结果
    print("\nSaving results...")
    save_results(history, Config.backbone_type)

    # 加载验证集最优模型，在测试集上做最终评估
    best_model_path = os.path.join(Config.save_dir, f'best_{Config.backbone_type}_model.pth')
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=Config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"\nLoaded best model from epoch {checkpoint['epoch']+1} (validation WER: {checkpoint['wer']:.4f})")
        final_test_loss, final_test_wer, final_test_cer = validate_model(model, dataloaders['test'], criterion)
        print(f"Final test results with best model:")
        print(f"  Test Loss: {final_test_loss:.4f}")
        print(f"  Test WER:  {final_test_wer:.4f}")
        print(f"  Test CER:  {final_test_cer:.4f}")

    # 保存最终模型
    final_model_path = os.path.join(Config.save_dir, f'final_{Config.backbone_type}_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history,
        'config': {
            'backbone_type': Config.backbone_type,
            'frame_size': Config.frame_size,
            'max_frames': Config.max_frames,
            'vocab_size': Config.vocab_size
        }
    }, final_model_path)

    print(f"\n✓ Training completed!")
    print(f"✓ Final model saved to: {final_model_path}")


if __name__ == '__main__':
    main()