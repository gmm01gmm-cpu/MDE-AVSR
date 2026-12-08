import torch
from torch import nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_, DropPath
from .layers import LayerNorm, PositionalEncodingFourier
from .sdta_encoder import SDTAEncoder
from timm.models.registry import register_model


class DynamicGroupMSA(nn.Module):
    """
    动态分组多头自注意力 (DG-MSA)
    """

    def __init__(self, dim, num_heads=4, group_ratio=0.25):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.group_ratio = group_ratio
        self.group_dim = int(dim * group_ratio)

        # 动态分组投影
        self.group_proj = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),  # 深度卷积降计算量
            nn.GELU(),
            nn.Conv2d(dim, self.group_dim, 1)  # 点卷积压缩组特征
        )

        # 通道对齐卷积
        self.channel_align = nn.Conv2d(self.group_dim, dim, 1)

        # 多头自注意力
        self.qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

        # 动态权重生成
        self.attn_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.group_dim, num_heads, 1),
            nn.Sigmoid()
        )

        # 层归一化
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_first")

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. 动态分组特征提取
        group_feat = self.group_proj(x)  # [B, group_dim, H, W]

        # 2. 生成注意力权重
        attn_weights = self.attn_weight(group_feat)  # [B, num_heads, 1, 1]

        # 3. 多头自注意力计算
        qkv = self.qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: t.view(B, self.num_heads, self.head_dim, H * W), qkv)

        # 4. 分组增强的注意力计算
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn * attn_weights.view(B, self.num_heads, 1, 1)  # 动态加权
        attn = attn.softmax(dim=-1)

        # 5. 特征聚合与投影
        x = (attn @ v).view(B, C, H, W)
        x = self.proj(x)

        # 6. 通道对齐
        aligned_group = self.channel_align(group_feat)

        # 7. 残差连接与归一化
        return self.norm(x + aligned_group)




class MSF_DWConv(nn.Module):
    """
    多尺度特征融合的深度可分离卷积 (MSF-DWConv)
    """

    def __init__(self, in_channels, kernel_sizes=[3, 5, 7]):
        super().__init__()
        self.groups = in_channels
        self.branches = nn.ModuleList()

        # 为每个核大小创建深度卷积分支
        for k in kernel_sizes:
            padding = k // 2
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size=k,
                              padding=padding, groups=in_channels, bias=False),
                    LayerNorm(in_channels, eps=1e-6, data_format="channels_first")
                )
            )

        # 自适应特征融合权重
        self.fusion_weights = nn.Parameter(torch.ones(len(kernel_sizes)))
        self.softmax = nn.Softmax(dim=0)
        self.post_norm = LayerNorm(in_channels, eps=1e-6, data_format="channels_first")

    def forward(self, x):
        # 多分支特征提取
        branch_outs = [branch(x) for branch in self.branches]

        # 自适应特征融合
        weights = self.softmax(self.fusion_weights)
        fused = sum(w * out for w, out in zip(weights, branch_outs))

        # 残差连接与归一化
        return self.post_norm(fused + x)



class InceptionConvEncoder(nn.Module):
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6, expan_ratio=4):
        super().__init__()
        mid_dim = int(dim * expan_ratio)

        # 点卷积扩展通道
        self.conv1 = nn.Sequential(
            nn.Conv2d(dim, mid_dim, 1, bias=False),
            LayerNorm(mid_dim, eps=1e-6, data_format="channels_first"),
            nn.GELU()
        )

        # 多尺度特征融合深度卷积
        self.dwconv = MSF_DWConv(mid_dim)

        # 动态分组注意力增强
        self.dgmsa = DynamicGroupMSA(mid_dim, num_heads=4)

        # 点卷积压缩通道
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_dim, dim, 1, bias=False),
            LayerNorm(dim, eps=1e-6, data_format="channels_first")
        )

        # 层缩放与DropPath
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim),
                                  requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.conv1(x)
        x = self.dwconv(x)
        x = self.dgmsa(x)  # 注意力增强
        x = self.conv2(x)

        if self.gamma is not None:
            x = self.gamma.unsqueeze(-1).unsqueeze(-1) * x

        return input + self.drop_path(x)


class EdgeNeXt(nn.Module):
    def __init__(self, in_chans=3, num_classes=1000,
                 depths=[3, 3, 9, 3], dims=[24, 48, 88, 168],
                 global_block=[0, 0, 0, 3], global_block_type=['None', 'None', 'None', 'SDTA'],
                 drop_path_rate=0., layer_scale_init_value=1e-6, head_init_scale=1., expan_ratio=4,
                 kernel_sizes=[7, 7, 7, 7], heads=[8, 8, 8, 8], use_pos_embd_xca=[False, False, False, False],
                 use_pos_embd_global=False, d2_scales=[2, 3, 4, 5], **kwargs):
        super().__init__()
        for g in global_block_type:
            assert g in ['None', 'SDTA']

        # 位置编码
        if use_pos_embd_global:
            self.pos_embd = PositionalEncodingFourier(dim=dims[0])
        else:
            self.pos_embd = None

        # 下采样层
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        # 特征提取层
        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage_blocks = []
            for j in range(depths[i]):
                if j > depths[i] - global_block[i] - 1:
                    if global_block_type[i] == 'SDTA':
                        stage_blocks.append(SDTAEncoder(
                            dim=dims[i], drop_path=dp_rates[cur + j],
                            expan_ratio=expan_ratio, scales=d2_scales[i],
                            use_pos_emb=use_pos_embd_xca[i], num_heads=heads[i]))
                else:
                    # 使用改进的InceptionConvEncoder
                    stage_blocks.append(InceptionConvEncoder(
                        dim=dims[i], drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value,
                        expan_ratio=expan_ratio))
            self.stages.append(nn.Sequential(*stage_blocks))
            cur += depths[i]

        # 分类头
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head_dropout = nn.Dropout(kwargs["classifier_dropout"])
        self.head = nn.Linear(dims[-1], num_classes)

        # 初始化
        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        self.head.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (LayerNorm, nn.LayerNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        # 特征提取流程
        x = self.downsample_layers[0](x)
        x = self.stages[0](x)

        # 位置编码
        if self.pos_embd:
            B, C, H, W = x.shape
            x = x + self.pos_embd(B, H, W)

        # 后续阶段
        for i in range(1, 4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)

        # 全局平均池化
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.norm(x)

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(self.head_dropout(x))
        return x


@register_model
def edgenext_xx_small(pretrained=False, **kwargs):
    model = EdgeNeXt(depths=[2, 2, 6, 2], dims=[24, 48, 88, 168], expan_ratio=4,
                     global_block=[0, 1, 1, 1],
                     global_block_type=['None', 'SDTA', 'SDTA', 'SDTA'],
                     use_pos_embd_xca=[False, True, False, False],
                     heads=[4, 4, 4, 4],
                     d2_scales=[2, 2, 3, 4],
                     **kwargs)
    return model