import os
import sys
import subprocess
from pathlib import Path
from tqdm import tqdm

# ===================== 配置 =====================
DATA_ROOT = "lrs2_v1/mvlrs_v1/main"

# 音频参数
SAMPLE_RATE = 16000
CHANNELS = 1

# ===============================================
def convert_mp4_to_wav(data_root):
    data_root = Path(data_root)

    # 递归查找所有 mp4 文件
    mp4_files = list(data_root.rglob("*.mp4"))

    print(f"🎬 找到 {len(mp4_files)} 个 MP4 文件")

    failed_files = []

    for mp4_path in tqdm(mp4_files, desc="Converting MP4 to WAV"):
        wav_path = mp4_path.with_suffix(".wav")

        # 如果已经存在 wav，跳过
        if wav_path.exists():
            continue

        try:
            # 构建 ffmpeg 命令
            cmd = [
                "ffmpeg",
                "-i", str(mp4_path),  # 输入文件
                "-ar", str(SAMPLE_RATE),  # 采样率
                "-ac", str(CHANNELS),  # 声道数
                "-c:a", "pcm_s16le",  # 音频编码
                "-y",  # 覆盖已存在的文件
                str(wav_path)  # 输出文件
            ]

            # 执行命令，捕获输出
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            # 检查是否成功
            if result.returncode != 0:
                print(f"⚠️ FFmpeg 转换失败: {mp4_path}")
                print(f"   错误信息: {result.stderr[:200]}")  # 只打印前200字符
                failed_files.append(mp4_path)
                continue

        except FileNotFoundError:
            print("❌ 未找到 ffmpeg，请确保已安装并添加到 PATH")
            sys.exit(1)
        except Exception as e:
            print(f"❌ 转换失败: {mp4_path}")
            print(f"   错误信息: {e}")
            failed_files.append(mp4_path)

    print("\n✅ 转换完成")
    print(f"成功: {len(mp4_files) - len(failed_files)}")
    print(f"失败: {len(failed_files)}")

    if failed_files:
        print("\n失败文件列表：")
        for f in failed_files[:10]:
            print(f"  {f}")
        if len(failed_files) > 10:
            print(f"  ... 共 {len(failed_files)} 个")


if __name__ == "__main__":
    if not os.path.exists(DATA_ROOT):
        print(f"❌ 目录不存在: {DATA_ROOT}")
        sys.exit(1)

    convert_mp4_to_wav(DATA_ROOT)