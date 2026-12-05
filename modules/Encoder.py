import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Union, Tuple
import math


class SpectralNorm(nn.Module):

    def __init__(self, module, use_sn=True):
        super().__init__()
        if use_sn:
            self.module = nn.utils.spectral_norm(module)
        else:
            self.module = module

    def forward(self, x):
        return self.module(x)


class SEBlock(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class CBAM(nn.Module):

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()

        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.channel_attention(x)
        x = x * ca

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(sa_input)
        x = x * sa

        return x


class ResidualBlock(nn.Module):

    def __init__(self, channels, kernel_size=3, dilation=1, attention='se',
                 use_sn=False, dropout_rate=0.0):
        super().__init__()

        padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2

        self.conv1 = nn.Sequential(
            nn.ReflectionPad2d(padding),
            SpectralNorm(nn.Conv2d(channels, channels, kernel_size,
                                   padding=0, dilation=dilation, bias=False), use_sn),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        self.conv2 = nn.Sequential(
            nn.ReflectionPad2d(padding),
            SpectralNorm(nn.Conv2d(channels, channels, kernel_size,
                                   padding=0, dilation=dilation, bias=False), use_sn),
            nn.InstanceNorm2d(channels)
        )

        if attention == 'se':
            self.attention = SEBlock(channels)
        elif attention == 'cbam':
            self.attention = CBAM(channels)
        else:
            self.attention = nn.Identity()

        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.attention(out)
        return F.relu(out + residual, inplace=True)


class EnhancedConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 dilation=1, use_bias=False, norm_type='instance',
                 activation='relu', use_sn=False, attention=None,
                 dropout_rate=0.0, residual=False):
        super().__init__()

        self.residual = residual and (in_channels == out_channels) and (stride == 1)

        padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2

        layers = []

        if padding > 0:
            layers.append(nn.ReflectionPad2d(padding))

        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                         padding=0, dilation=dilation, bias=use_bias)
        layers.append(SpectralNorm(conv, use_sn))

        if norm_type == 'batch':
            layers.append(nn.BatchNorm2d(out_channels))
        elif norm_type == 'instance':
            layers.append(nn.InstanceNorm2d(out_channels))
        elif norm_type == 'group':
            num_groups = min(32, out_channels)
            while out_channels % num_groups != 0 and num_groups > 1:
                num_groups -= 1
            layers.append(nn.GroupNorm(num_groups, out_channels))
        elif norm_type == 'layer':
            layers.append(nn.GroupNorm(1, out_channels))

        if activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'leaky_relu':
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == 'gelu':
            layers.append(nn.GELU())
        elif activation == 'swish':
            layers.append(nn.SiLU(inplace=True))

        if dropout_rate > 0:
            layers.append(nn.Dropout2d(dropout_rate))

        self.main = nn.Sequential(*layers)

        if attention == 'se':
            self.attention = SEBlock(out_channels)
        elif attention == 'cbam':
            self.attention = CBAM(out_channels)
        else:
            self.attention = nn.Identity()

        if self.residual and in_channels != out_channels:
            self.projection = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        out = self.main(x)
        out = self.attention(out)

        if self.residual:
            if hasattr(self, 'projection'):
                x = self.projection(x)
            out = out + x

        return out


class MultiScaleBlock(nn.Module):

    def __init__(self, in_channels, out_channels, use_sn=False):
        super().__init__()

        mid_channels = out_channels // 4

        self.branch1 = EnhancedConvBlock(in_channels, mid_channels, 1,
                                         use_sn=use_sn, activation='relu')
        self.branch2 = EnhancedConvBlock(in_channels, mid_channels, 3,
                                         use_sn=use_sn, activation='relu')
        self.branch3 = EnhancedConvBlock(in_channels, mid_channels, 5,
                                         use_sn=use_sn, activation='relu')
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            EnhancedConvBlock(in_channels, mid_channels, 1,
                              use_sn=use_sn, activation='relu')
        )

        self.fusion = EnhancedConvBlock(out_channels, out_channels, 1,
                                        use_sn=use_sn, activation='relu',
                                        attention='se')

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)

        out = torch.cat([b1, b2, b3, b4], dim=1)
        return self.fusion(out)


class EnhancedUNetEncoder(nn.Module):

    def __init__(self,
                 in_channels: int = 3,
                 base_channels: int = 64,
                 depth: int = 5,
                 channel_multiplier: List[int] = None,
                 use_multiscale: bool = True,
                 use_residual: bool = True,
                 attention_type: str = 'se',  # 'se', 'cbam', None
                 norm_type: str = 'instance',
                 activation: str = 'relu',
                 use_sn: bool = False,
                 dropout_rate: float = 0.1,
                 use_dilation: bool = True):

        super().__init__()

        if channel_multiplier is None:
            channel_multiplier = [1, 2, 4, 8, 16, 32][:depth + 1]
        elif len(channel_multiplier) < depth + 1:
            last_mult = channel_multiplier[-1]
            while len(channel_multiplier) < depth + 1:
                channel_multiplier.append(last_mult * 2)

        self.depth = depth
        self.use_multiscale = use_multiscale

        self.input_conv = EnhancedConvBlock(
            in_channels, base_channels, kernel_size=7,
            norm_type=norm_type, activation=activation, use_sn=use_sn
        )

        self.encoder_blocks = nn.ModuleList()
        self.downsample_blocks = nn.ModuleList()

        for i in range(depth):
            in_ch = base_channels * channel_multiplier[i]
            out_ch = base_channels * channel_multiplier[i + 1] if i < depth - 1 else in_ch

            if use_multiscale and i > 0:  # 从第二层开始使用多尺度
                block = MultiScaleBlock(in_ch, in_ch, use_sn=use_sn)
            else:
                blocks = []
                num_blocks = 2 if i < 2 else 3  # 深层使用更多块
                for j in range(num_blocks):
                    dilation = 2 ** j if use_dilation and i >= 2 else 1
                    blocks.append(ResidualBlock(
                        in_ch, dilation=dilation, attention=attention_type,
                        use_sn=use_sn, dropout_rate=dropout_rate if i > 1 else 0
                    ))
                block = nn.Sequential(*blocks)

            self.encoder_blocks.append(block)

            if i < depth - 1:
                downsample = EnhancedConvBlock(
                    in_ch, out_ch, kernel_size=4, stride=2,
                    norm_type=norm_type, activation=activation,
                    use_sn=use_sn, attention=attention_type,
                    dropout_rate=dropout_rate if i > 0 else 0
                )
                self.downsample_blocks.append(downsample)

        final_channels = base_channels * channel_multiplier[depth - 1]
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(final_channels, max(final_channels // 4, 1), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(final_channels // 4, 1), final_channels, 1),
            nn.Sigmoid()
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:

        skip_connections = []

        x = self.input_conv(x)
        skip_connections.append(x)

        for i in range(self.depth):
            x = self.encoder_blocks[i](x)

            if i < self.depth - 1:
                skip_connections.append(x)  # 保存下采样前的特征
                x = self.downsample_blocks[i](x)

        context = self.global_context(x)
        x = x * context

        return x, skip_connections

    def get_feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = []

        x = self.input_conv(x)
        features.append(x)

        for i in range(self.depth):
            x = self.encoder_blocks[i](x)
            features.append(x)

            if i < self.depth - 1:
                x = self.downsample_blocks[i](x)

        return features


if __name__ == "__main__":
    encoder = EnhancedUNetEncoder(
        in_channels=3,
        base_channels=64,
        depth=5,
        use_multiscale=True,
        attention_type='se',
        use_sn=True,
        dropout_rate=0.1
    )

    x = torch.randn(2, 3, 256, 256)
    output, skip_connections = encoder(x)

    print(f"输入尺寸: {x.shape}")
    print(f"输出尺寸: {output.shape}")
    print(f"跳跃连接数量: {len(skip_connections)}")
    for i, skip in enumerate(skip_connections):
        print(f"跳跃连接 {i}: {skip.shape}")

    total_params = sum(p.numel() for p in encoder.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")