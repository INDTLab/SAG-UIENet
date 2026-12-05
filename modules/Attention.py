import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class SaliencyGuidedAttention(nn.Module):

    def __init__(self,
                 in_channels: int,
                 reduction_ratio: int = 8,
                 use_spatial_attention: bool = True,
                 use_channel_attention: bool = True,
                 saliency_weight: float = 1.0):

        super(SaliencyGuidedAttention, self).__init__()

        self.in_channels = in_channels
        self.use_spatial_attention = use_spatial_attention
        self.use_channel_attention = use_channel_attention
        self.saliency_weight = saliency_weight

        if use_channel_attention:
            self.channel_attention = ChannelAttention(in_channels, reduction_ratio)

        if use_spatial_attention:
            self.spatial_attention = SpatialAttention()

        self.feature_fusion = FeatureFusion(in_channels)

    def forward(self, x: torch.Tensor, saliency_map: torch.Tensor) -> torch.Tensor:

        if saliency_map.shape[2:] != x.shape[2:]:
            saliency_map = F.interpolate(saliency_map, size=x.shape[2:], mode='bilinear', align_corners=False)

        residual = x

        if self.use_channel_attention:
            channel_att = self.channel_attention(x, saliency_map)
            x = x * channel_att

        if self.use_spatial_attention:
            spatial_att = self.spatial_attention(x, saliency_map)
            x = x * spatial_att

        x = self.feature_fusion(x, residual, saliency_map)

        return x


class ChannelAttention(nn.Module):

    def __init__(self, in_channels: int, reduction_ratio: int = 8):
        super(ChannelAttention, self).__init__()

        reduced_channels = max(1, in_channels // reduction_ratio)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, reduced_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, in_channels, 1, bias=False)
        )

        self.saliency_modulation_v1 = nn.Sequential(
            nn.Conv2d(1, reduced_channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, 1, 1, bias=False),  # 输出单通道
            nn.Sigmoid()
        )

        self.saliency_global_mod = nn.Sequential(
            nn.Conv2d(1, reduced_channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(reduced_channels, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

        self.fusion_weight = nn.Parameter(torch.tensor(0.5))

    def forward_v1(self, x: torch.Tensor, saliency: torch.Tensor) -> torch.Tensor:

        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        channel_att = torch.sigmoid(avg_out + max_out)  # [B, C, 1, 1]

        saliency_spatial_mod = self.saliency_modulation_v1(saliency)  # [B, 1, H, W]

        enhanced_att = channel_att * (1 + saliency_spatial_mod)  # [B, C, H, W]

        return enhanced_att

    def forward_v2(self, x: torch.Tensor, saliency: torch.Tensor) -> torch.Tensor:

        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        base_channel_att = torch.sigmoid(avg_out + max_out)

        salient_mask = (saliency > 0.5).float()
        non_salient_mask = 1 - salient_mask

        salient_global = self.saliency_global_mod(salient_mask)

        enhanced_att = base_channel_att * (1 + salient_global * salient_mask.mean(dim=[2, 3], keepdim=True))

        return enhanced_att

    def forward_v3(self, x: torch.Tensor, saliency: torch.Tensor) -> torch.Tensor:

        B, C, H, W = x.shape

        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        base_channel_att = torch.sigmoid(avg_out + max_out)  # [B, C, 1, 1]

        saliency_ratio = torch.mean(saliency, dim=[2, 3], keepdim=True)  # [B, 1, 1, 1]

        spatial_modulation = saliency * saliency_ratio  # [B, 1, H, W]

        enhanced_att = base_channel_att * (1 + spatial_modulation)

        return enhanced_att

    def forward(self, x: torch.Tensor, saliency: torch.Tensor) -> torch.Tensor:
        return self.forward_v3(x, saliency)



class SpatialAttention(nn.Module):

    def __init__(self, kernel_size: int = 7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.saliency_weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor, saliency: torch.Tensor):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        enhanced_att = spatial_att * (1 + self.saliency_weight * saliency)
        return enhanced_att



class SaliencyProcessor(nn.Module):

    def __init__(self):
        super(SaliencyProcessor, self).__init__()

        self.multi_scale = nn.ModuleList([
            nn.Conv2d(1, 1, 3, padding=1, bias=False),
            nn.Conv2d(1, 1, 5, padding=2, bias=False),
            nn.Conv2d(1, 1, 7, padding=3, bias=False)
        ])

        self.fusion = nn.Conv2d(3, 1, 1, bias=False)

    def forward(self, saliency: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:

        if saliency.dim() == 3:
            saliency = saliency.unsqueeze(1)  # [B, H, W] -> [B, 1, H, W]

        if saliency.shape[-2:] != target_size:
            saliency = F.interpolate(saliency, size=target_size, mode='bilinear', align_corners=False)

        saliency = torch.clamp(saliency, 0, 1)

        multi_scale_features = []
        for conv in self.multi_scale:
            feature = torch.sigmoid(conv(saliency))
            multi_scale_features.append(feature)

        fused = torch.cat(multi_scale_features, dim=1)
        processed = torch.sigmoid(self.fusion(fused))

        return processed


class FeatureFusion(nn.Module):

    def __init__(self, in_channels: int):
        super(FeatureFusion, self).__init__()

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2 + 1, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 1, bias=False)
        )

        self.gate = nn.Sequential(
            nn.Conv2d(in_channels + 1, 1, 3, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, enhanced_x: torch.Tensor, residual: torch.Tensor, saliency: torch.Tensor) -> torch.Tensor:

        concat_features = torch.cat([enhanced_x, residual, saliency], dim=1)
        fused = self.fusion_conv(concat_features)

        gate_input = torch.cat([fused, saliency], dim=1)
        gate_weight = self.gate(gate_input)

        output = residual + gate_weight * fused

        return output


def apply_saliency_attention(image: torch.Tensor,
                             saliency_map: torch.Tensor,
                             model: SaliencyGuidedAttention) -> torch.Tensor:

    with torch.no_grad() if not model.training else torch.enable_grad():
        enhanced_features = model(image, saliency_map)

    return enhanced_features


def create_saliency_attention_model(in_channels: int = 256,
                                    reduction_ratio: int = 8,
                                    saliency_weight: float = 1.0) -> SaliencyGuidedAttention:

    model = SaliencyGuidedAttention(
        in_channels=in_channels,
        reduction_ratio=reduction_ratio,
        use_spatial_attention=True,
        use_channel_attention=True,
        saliency_weight=saliency_weight
    )

    return model


if __name__ == "__main__":
    attention_model = create_saliency_attention_model(in_channels=256)

    batch_size, channels, height, width = 2, 256, 64, 64
    input_features = torch.randn(batch_size, channels, height, width)
    saliency_map = torch.randint(0, 2, (batch_size, 1, height, width)).float()

    enhanced_features = attention_model(input_features, saliency_map)

    print(f"输入特征形状: {input_features.shape}")
    print(f"显著图形状: {saliency_map.shape}")
    print(f"增强后特征形状: {enhanced_features.shape}")

    enhancement_ratio = torch.mean(enhanced_features) / torch.mean(input_features)
    print(f"平均增强比例: {enhancement_ratio:.4f}")