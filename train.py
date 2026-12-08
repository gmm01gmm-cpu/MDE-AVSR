 import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
import pandas as pd
import random
import numpy as np
import os
import json
import librosa
import soundfile as sf
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from modelss import get_model_class
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')
from collections import Counter
import math
from pathlib import Path
import subprocess
import Levenshtein


def seed_everything(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)


class AudioDataset(Dataset):
    def __init__(self, data_list, char_map, training=False, sample_rate=16000, max_duration=10):
        self.data_list = data_list
        self.char_map = char_map
        self.training = training
        self.sample_rate = sample_rate
        self.max_duration = max_duration

        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=80,
            power=2.0
        )

    def __len__(self):
        """必须存在，否则 DataLoader 会直接报错"""
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        audio_path = item['audio_path']
        text = item['text']

        # 直接加载WAV文件
        if not os.path.exists(audio_path):
            print(f"⚠️ 音频文件不存在: {audio_path}")
            empty_spec = torch.zeros(100, 80)
            empty_text = torch.tensor([self.char_map['<eos>']])
            return empty_spec, empty_text

        try:
            waveform, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
            waveform = torch.tensor(waveform).unsqueeze(0)
        except Exception as e:
            print(f"⚠️ 加载音频失败 {audio_path}: {e}")
            empty_spec = torch.zeros(100, 80)
            empty_text = torch.tensor([self.char_map['<eos>']])
            return empty_spec, empty_text

        # 截断过长音频
        max_samples = self.sample_rate * self.max_duration
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]

        # 生成梅尔频谱图
        mel_spec = self.mel_transform(waveform)
        mel_spec = torch.log(mel_spec + 1e-6)

        # 归一化
        mean = mel_spec.mean()
        std = mel_spec.std()
        mel_spec = (mel_spec - mean) / (std + 1e-6)

        # 数据增强（仅训练时）
        if self.training:
            if random.random() < 0.3:
                mel_spec += torch.randn_like(mel_spec) * 0.01

            if random.random() < 0.5:
                # 时间拉伸（可选，当前注释掉）
                # stretch_factor = random.uniform(0.9, 1.1)
                # mel_spec = torchaudio.functional.time_stretch(
                #     mel_spec, self.sample_rate, stretch_factor
                # )
                pass

        # 文本转索引
        text_indices = [
                           self.char_map.get(ch.upper(), self.char_map['<unk>'])
                           for ch in text
                       ] + [self.char_map['<eos>']]

        return mel_spec.squeeze(0).transpose(0, 1), torch.tensor(text_indices)


def collate_fn(batch):
    """自定义collate函数处理变长序列"""
    specs = []
    texts = []
    spec_lengths = []
    text_lengths = []

    for spec, text in batch:
        specs.append(spec)
        texts.append(text)
        spec_lengths.append(spec.shape[0])
        text_lengths.append(len(text))

    # 填充到相同长度
    max_spec_len = max(spec_lengths)
    max_text_len = max(text_lengths)

    padded_specs = []
    padded_texts = []

    for spec, text in zip(specs, texts):
        # 填充频谱图
        pad_spec = torch.zeros(max_spec_len, spec.shape[1])
        pad_spec[:spec.shape[0], :] = spec
        padded_specs.append(pad_spec)

        # 填充文本
        pad_text = torch.full((max_text_len,), 0, dtype=torch.long)  # 0是padding标记
        pad_text[:len(text)] = text
        padded_texts.append(pad_text)

    return torch.stack(padded_specs), torch.stack(padded_texts), torch.tensor(spec_lengths), torch.tensor(text_lengths)


def calculate_wer_cer(pred_strings, target_strings):
    """计算WER和CER"""
    total_wer = 0
    total_cer = 0
    count = len(pred_strings)

    for pred, target in zip(pred_strings, target_strings):
        # 计算WER
        pred_words = pred.split()
        target_words = target.split()
        if len(target_words) > 0:
            wer = Levenshtein.distance(pred_words, target_words) / len(target_words)
        else:
            wer = 0 if len(pred_words) == 0 else 1
        total_wer += wer

        # 计算CER
        if len(target) > 0:
            cer = Levenshtein.distance(pred, target) / len(target)
        else:
            cer = 0 if len(pred) == 0 else 1
        total_cer += cer

    return total_wer / count, total_cer / count


def decode_predictions(logits, char_map_inv):
    """解码预测结果"""
    # logits: [batch, time, vocab_size]
    pred_indices = torch.argmax(logits, dim=-1)

    pred_strings = []
    for seq in pred_indices:
        chars = []
        last_char = None
        for idx in seq:
            idx_item = idx.item()
            if idx_item == 0:  # padding
                continue
            if idx_item == char_map_inv.get('<eos>', -1):
                break
            if idx_item != last_char:  # 移除重复字符
                char = char_map_inv.get(idx_item, '<unk>')
                chars.append(char)
                last_char = idx_item
        pred_strings.append(''.join(chars))

    return pred_strings


def load_lrs2_dataset(data_root="lrs2_v1/mvlrs_v1/main", batch_size=16, test_size=0.1):
    """加载LRS2数据集"""
    print("=" * 60)
    print("加载LRS2数据集...")
    print("=" * 60)

    # 收集所有样本
    samples = []
    data_root = Path(data_root)

    # 遍历所有数字文件夹
    for folder in sorted(data_root.iterdir()):
        if folder.is_dir() and folder.name.isdigit():
            # 查找所有mp4文件对应的wav文件
            for mp4_file in folder.glob("*.mp4"):
                # 构建对应的wav文件路径（假设wav与mp4在同一目录，同名但后缀为.wav）
                wav_file = mp4_file.with_suffix('.wav')
                txt_file = mp4_file.with_suffix('.txt')

                if wav_file.exists() and txt_file.exists():
                    # 读取文本内容
                    with open(txt_file, 'r') as f:
                        lines = f.readlines()
                        if lines and lines[0].startswith("Text:"):
                            text = lines[0].replace("Text:", "").strip()
                            if text:  # 只保留非空文本
                                samples.append({
                                    'audio_path': str(wav_file),  # 使用WAV文件路径
                                    'text': text
                                })

    print(f"找到 {len(samples)} 个有效样本")

    # 创建字符映射表
    all_chars = set()
    for sample in samples:
        all_chars.update(sample['text'].upper())

    # 添加特殊标记
    special_tokens = ['<pad>', '<unk>', '<eos>']
    char_list = special_tokens + sorted(list(all_chars))
    char_map = {char: idx for idx, char in enumerate(char_list)}
    char_map_inv = {idx: char for char, idx in char_map.items()}

    print(f"字符集大小: {len(char_map)}")
    print(f"字符: {char_list[:20]}...")

    # 分割数据集
    train_samples, test_samples = train_test_split(samples, test_size=test_size, random_state=42)
    train_samples, val_samples = train_test_split(train_samples, test_size=0.1, random_state=42)

    print(f"训练集: {len(train_samples)} 样本")
    print(f"验证集: {len(val_samples)} 样本")
    print(f"测试集: {len(test_samples)} 样本")

    # 创建数据集
    train_dataset = AudioDataset(train_samples, char_map, training=True)
    val_dataset = AudioDataset(val_samples, char_map, training=False)
    test_dataset = AudioDataset(test_samples, char_map, training=False)

    # 创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader, char_map, char_map_inv, len(char_map)


def save_results(history, model_name='mamba_asr', save_dir='output'):
    """保存实验结果：曲线图和CSV数据"""
    os.makedirs(save_dir, exist_ok=True)
    results_dir = os.path.join(save_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 损失曲线
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2, color='blue')
    axes[0].plot(history['test_loss'], label='Test Loss', linewidth=2, color='green')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Test Loss', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # WER曲线
    axes[1].plot(history['train_wer'], label='Train WER', linewidth=2, color='blue')
    axes[1].plot(history['test_wer'], label='Test WER', linewidth=2, color='green')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('WER', fontsize=12)
    axes[1].set_title('Word Error Rate', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    # CER曲线
    axes[2].plot(history['train_cer'], label='Train CER', linewidth=2, color='blue')
    axes[2].plot(history['test_cer'], label='Test CER', linewidth=2, color='green')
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


def train_and_evaluate(
        data_root="lrs2_v1/mvlrs_v1/main",
        model_type="mamba_asr",
        epochs=50,
        batch_size=16,
        lr=1e-4,
        do_train=True,
        do_test=True
):
    """主训练函数"""
    # 确保输出目录存在
    os.makedirs("output", exist_ok=True)

    # 设置随机种子
    seed_everything(42)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print(f"数据集路径: {data_root}")
    print(f"模型类型: {model_type}")
    print(f"训练轮数: {epochs}")
    print(f"批次大小: {batch_size}")
    print(f"学习率: {lr}")
    print("=" * 60)

    # 加载数据集
    train_loader, val_loader, test_loader, char_map, char_map_inv, vocab_size = load_lrs2_dataset(
        data_root, batch_size
    )

    # 获取输入维度
    input_size = 80  # n_mels=80

    print(f"模型配置: 输入维度={input_size}, 输出维度={vocab_size}")

    # 模型初始化
    model_cls = get_model_class(model_type)
    model = model_cls(
        input_size=input_size,
        vocab_size=vocab_size,
        hidden_size=256,
        num_layers=6,
        dropout=0.2
    ).to(device)

    print(f"创建 {model_type} 模型，参数数量: {sum(p.numel() for p in model.parameters()):,}")

    # 使用CTC损失
    criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)

    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=lr * 0.01
    )

    # 训练历史
    history = {
        'train_loss': [], 'test_loss': [],
        'train_wer': [], 'test_wer': [],
        'train_cer': [], 'test_cer': []
    }
    best_val_wer = float('inf')

    if do_train:
        print("\n" + "=" * 60)
        print("开始训练...")
        print("=" * 60)

        for epoch in range(epochs):
            # 训练阶段
            model.train()
            train_losses = []
            train_predictions = []
            train_targets = []

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]")

            for specs, texts, spec_lengths, text_lengths in progress_bar:
                specs = specs.to(device)
                texts = texts.to(device)
                spec_lengths = spec_lengths.to(device)
                text_lengths = text_lengths.to(device)

                optimizer.zero_grad()

                # 前向传播
                output = model(specs)  # [batch, time, vocab_size]

                # CTC损失需要log softmax
                log_probs = torch.log_softmax(output.transpose(0, 1), dim=-1)  # [time, batch, vocab_size]

                loss = criterion(log_probs, texts, spec_lengths, text_lengths)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                train_losses.append(loss.item())

                # 解码预测
                pred_strings = decode_predictions(output, char_map_inv)
                target_strings = []
                for text_seq in texts:
                    chars = []
                    for idx in text_seq:
                        idx_item = idx.item()
                        if idx_item == 0:  # padding
                            continue
                        if idx_item == char_map['<eos>']:
                            break
                        chars.append(char_map_inv.get(idx_item, '<unk>'))
                    target_strings.append(''.join(chars))

                train_predictions.extend(pred_strings)
                train_targets.extend(target_strings)

                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

            # 计算训练指标
            train_loss = np.mean(train_losses)
            train_wer, train_cer = calculate_wer_cer(train_predictions, train_targets)

            history['train_loss'].append(train_loss)
            history['train_wer'].append(train_wer)
            history['train_cer'].append(train_cer)

            # 验证阶段
            model.eval()
            val_losses = []
            val_predictions = []
            val_targets = []

            with torch.no_grad():
                for specs, texts, spec_lengths, text_lengths in val_loader:
                    specs = specs.to(device)
                    texts = texts.to(device)
                    spec_lengths = spec_lengths.to(device)
                    text_lengths = text_lengths.to(device)

                    output = model(specs)
                    log_probs = torch.log_softmax(output.transpose(0, 1), dim=-1)
                    loss = criterion(log_probs, texts, spec_lengths, text_lengths)
                    val_losses.append(loss.item())

                    # 解码预测
                    pred_strings = decode_predictions(output, char_map_inv)
                    target_strings = []
                    for text_seq in texts:
                        chars = []
                        for idx in text_seq:
                            idx_item = idx.item()
                            if idx_item == 0:
                                continue
                            if idx_item == char_map['<eos>']:
                                break
                            chars.append(char_map_inv.get(idx_item, '<unk>'))
                        target_strings.append(''.join(chars))

                    val_predictions.extend(pred_strings)
                    val_targets.extend(target_strings)

            val_loss = np.mean(val_losses)
            val_wer, val_cer = calculate_wer_cer(val_predictions, val_targets)

            # 测试阶段
            test_losses = []
            test_predictions = []
            test_targets = []

            with torch.no_grad():
                for specs, texts, spec_lengths, text_lengths in test_loader:
                    specs = specs.to(device)
                    texts = texts.to(device)
                    spec_lengths = spec_lengths.to(device)
                    text_lengths = text_lengths.to(device)

                    output = model(specs)
                    log_probs = torch.log_softmax(output.transpose(0, 1), dim=-1)
                    loss = criterion(log_probs, texts, spec_lengths, text_lengths)
                    test_losses.append(loss.item())

                    pred_strings = decode_predictions(output, char_map_inv)
                    target_strings = []
                    for text_seq in texts:
                        chars = []
                        for idx in text_seq:
                            idx_item = idx.item()
                            if idx_item == 0:
                                continue
                            if idx_item == char_map['<eos>']:
                                break
                            chars.append(char_map_inv.get(idx_item, '<unk>'))
                        target_strings.append(''.join(chars))

                    test_predictions.extend(pred_strings)
                    test_targets.extend(target_strings)

            test_loss = np.mean(test_losses)
            test_wer, test_cer = calculate_wer_cer(test_predictions, test_targets)

            history['test_loss'].append(test_loss)
            history['test_wer'].append(test_wer)
            history['test_cer'].append(test_cer)

            # 更新学习率
            scheduler.step()

            # 保存最佳模型
            if val_wer < best_val_wer:
                best_val_wer = val_wer
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_wer': val_wer,
                    'val_cer': val_cer,
                    'char_map': char_map,
                    'char_map_inv': char_map_inv
                }, 'output/best_model.pth')
                print(f"✓ 保存最佳模型: Epoch {epoch + 1}, Val WER: {val_wer:.4f}, Val CER: {val_cer:.4f}")

            print(f'Epoch {epoch + 1}/{epochs}: '
                  f'Train Loss: {train_loss:.4f}, WER: {train_wer:.4f}, CER: {train_cer:.4f} | '
                  f'Test Loss: {test_loss:.4f}, WER: {test_wer:.4f}, CER: {test_cer:.4f}')

            # 每10个epoch保存结果图
            if (epoch + 1) % 10 == 0:
                save_results(history, model_name='mamba_asr')

    if do_test:
        print("\n" + "=" * 60)
        print("开始测试（基于验证集最优模型）...")
        print("=" * 60)

        # 加载最佳模型
        if os.path.exists('output/best_model.pth'):
            checkpoint = torch.load('output/best_model.pth')
            model.load_state_dict(checkpoint['model_state_dict'])
            char_map = checkpoint['char_map']
            char_map_inv = checkpoint['char_map_inv']
            print(f"✓ 加载最佳模型 (Epoch {checkpoint['epoch'] + 1}, "
                  f"Val WER: {checkpoint['val_wer']:.4f})")

        # 测试集评估
        model.eval()
        test_predictions = []
        test_targets = []

        with torch.no_grad():
            for specs, texts, spec_lengths, text_lengths in tqdm(test_loader, desc="Testing"):
                specs = specs.to(device)
                texts = texts.to(device)

                output = model(specs)
                pred_strings = decode_predictions(output, char_map_inv)

                target_strings = []
                for text_seq in texts:
                    chars = []
                    for idx in text_seq:
                        idx_item = idx.item()
                        if idx_item == 0:
                            continue
                        if idx_item == char_map['<eos>']:
                            break
                        chars.append(char_map_inv.get(idx_item, '<unk>'))
                    target_strings.append(''.join(chars))

                test_predictions.extend(pred_strings)
                test_targets.extend(target_strings)

        # 计算测试指标
        test_wer, test_cer = calculate_wer_cer(test_predictions, test_targets)

        print("\n" + "=" * 60)
        print("测试结果（基于验证集最优模型）:")
        print("=" * 60)
        print(f"测试集 WER: {test_wer:.4f}")
        print(f"测试集 CER: {test_cer:.4f}")

        # 保存测试结果
        test_results_df = pd.DataFrame({
            'predicted': test_predictions,
            'target': test_targets
        })
        test_results_df.to_csv('output/test_predictions.csv', index=False)
        print(f"✓ 测试结果已保存到: output/test_predictions.csv")

        # 保存最终指标
        with open('output/test_metrics.txt', 'w') as f:
            f.write(f"Test WER: {test_wer:.4f}\n")
            f.write(f"Test CER: {test_cer:.4f}\n")

        # 显示一些示例
        print("\n示例预测:")
        for i in range(min(5, len(test_predictions))):
            print(f"目标: {test_targets[i]}")
            print(f"预测: {test_predictions[i]}")
            print("-" * 40)

    # 保存最终结果
    save_results(history, model_name='mamba_asr')

    return history


def main():
    """主函数"""
    config = {
        'data_root': "lrs2_v1/mvlrs_v1/main",  # LRS2数据集路径
        'model_type': "mamba_asr",  # 模型类型
        'epochs': 50,  # 训练轮数
        'batch_size': 2,  # 批次大小（根据GPU内存调整）
        'lr': 1e-4,  # 学习率
        'do_train': True,  # 是否训练
        'do_test': True  # 是否测试
    }

    train_and_evaluate(**config)


if __name__ == "__main__":
    main()