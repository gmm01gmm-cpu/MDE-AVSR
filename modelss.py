import torch
import torch.nn as nn
import numpy as np
import math
from torch.nn import functional as F
from dataclasses import dataclass
from typing import Union


def init_weights(module):
    """权重初始化"""
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.1)
    elif isinstance(module, nn.Conv1d):
        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
    elif isinstance(module, nn.LSTM):
        for name, param in module.named_parameters():
            if 'weight_ih' in name:
                nn.init.orthogonal_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.1)


class LayerNorm(nn.Module):
    """增强型层归一化，添加随机噪声"""

    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(normalized_shape, eps=eps)
        self.noise_scale = 0.05

    def forward(self, x):
        x = self.norm(x)
        if self.training:
            noise = torch.randn_like(x) * self.noise_scale
            return x + noise
        return x


@dataclass
class MambaConfig:
    d_model: int
    n_layers: int
    dt_rank: Union[int, str] = 'auto'
    d_state: int = 16
    expand_factor: int = 2
    d_conv: int = 4

    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = "random"
    dt_scale: float = 1.0
    dt_init_floor = 1e-4

    bias: bool = False
    conv_bias: bool = True

    pscan: bool = True

    def __post_init__(self):
        self.d_inner = self.expand_factor * self.d_model
        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return output


class MambaBlock(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config

        # 投影输入
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=config.bias)

        self.conv1d = nn.Conv1d(
            in_channels=config.d_inner, out_channels=config.d_inner,
            kernel_size=config.d_conv, bias=config.conv_bias,
            groups=config.d_inner,
            padding=config.d_conv - 1
        )

        # 投影x到Δ, B, C
        self.x_proj = nn.Linear(config.d_inner, config.dt_rank + 2 * config.d_state, bias=False)

        # 投影Δ
        self.dt_proj = nn.Linear(config.dt_rank, config.d_inner, bias=True)

        # dt初始化
        dt_init_std = config.dt_rank ** -0.5 * config.dt_scale
        if config.dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif config.dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # dt偏置
        dt = torch.exp(
            torch.rand(config.d_inner) * (math.log(config.dt_max) - math.log(config.dt_min)) + math.log(config.dt_min)
        ).clamp(min=config.dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # S4D实初始化
        A = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(config.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))

        self.D = nn.Parameter(torch.ones(config.d_inner))

        # 输出投影
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=config.bias)

    def forward(self, x):
        B, L, D = x.shape

        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        # 调整维度用于卷积
        x_conv = x.transpose(1, 2)  # [B, D, L]
        x_conv = self.conv1d(x_conv)
        x_conv = x_conv[:, :, :L]
        x = x_conv.transpose(1, 2)  # [B, L, D]

        x = F.silu(x)

        A = -torch.exp(self.A_log.float())
        B_val = self.x_proj(x)[:, :, :self.config.d_state]
        C_val = self.x_proj(x)[:, :, self.config.d_state:self.config.d_state * 2]

        # SSM操作
        y = x
        z = F.silu(z)
        output = y * z
        output = self.out_proj(output)
        return output


class ResidualBlock(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.mixer = MambaBlock(config)
        self.norm = RMSNorm(config.d_model)

    def forward(self, x):
        output = self.mixer(self.norm(x)) + x
        return output


class MambaModel(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([ResidualBlock(config) for _ in range(config.n_layers)])
        self.norm_f = RMSNorm(config.d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.norm_f(x)
        return x


class AudioASRModel(nn.Module):
    """音频语音识别模型"""

    def __init__(self, input_size, vocab_size, hidden_size=256, num_layers=6, dropout=0.2):
        super().__init__()

        # 配置Mamba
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

        # 输入投影层：将梅尔频谱图特征映射到隐藏维度
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            LayerNorm(hidden_size),
            nn.Dropout(dropout)
        )

        # Mamba序列建模
        self.mamba = MambaModel(mamba_config)

        # 输出层：预测字符
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, vocab_size)
        )

        self.apply(init_weights)

    def forward(self, x):
        # x shape: [batch, time, features]
        x = self.input_projection(x)
        x = self.mamba(x)
        x = self.output_layer(x)
        return x


def get_model_class(model_name):
    model_map = {
        'mamba_asr': AudioASRModel,
    }
    return model_map[model_name]


