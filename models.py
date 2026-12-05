# -*- codign:utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
import functools
import kornia
from PIL import Image

import utils as mutil
import torch.nn.functional as F
from modules.Attention import SaliencyGuidedAttention
from modules.Encoder import EnhancedUNetEncoder, EnhancedConvBlock
from USOD.test_produce_maps import produce_sodMaps




class SpatialPriorAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.feature_conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.prior_conv = nn.Conv2d(1, 1, kernel_size=1)
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 可学习权重系数

    def forward(self, x, binary_mask):

        if binary_mask.shape[2:] != x.shape[2:]:
            binary_mask = F.interpolate(binary_mask, size=x.shape[2:], mode='bilinear', align_corners=False)

        feature_attn = torch.sigmoid(self.feature_conv(x))

        prior_attn = torch.sigmoid(self.prior_conv(binary_mask))

        combined_attn = self.alpha * prior_attn + (1 - self.alpha) * feature_attn

        return x * combined_attn




class SEBlock(nn.Module):
    def __init__(self, channel, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.InstanceNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.InstanceNorm2d(in_channels)
        )

    def forward(self, x):
        return x + self.conv(x)





class ProgressiveUpsample(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, use_bias, use_sn):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                      dilation=dilation, bias=use_bias),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True)
        )
        self.res_block = ResidualBlock(out_channels)

    def forward(self, x):
        x = self.conv(x)
        return self.res_block(x)


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


# class SDI(nn.Module):
#     def __init__(self, in_channels, out_channels):
#         super().__init__()
#
#         self.convs = nn.ModuleList([nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1) for _ in range(4)])
#
#     def forward(self, xs, anchor):
#         ans = torch.ones_like(anchor)
#
#         target_size = anchor.shape[-1]
#
#         for i, x in enumerate(xs):
#             if x.shape[-1] > target_size:
#                 x = F.adaptive_avg_pool2d(x, (target_size, target_size))
#             elif x.shape[-1] < target_size:
#                 x = F.interpolate(x, size=(target_size, target_size), mode='bilinear', align_corners=True)
#
#             ans = ans * self.convs[i](x)
#
#         return ans

class SDI(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
            for _ in range(4)
        ])

    def forward(self, xs, anchor):

        target_h, target_w = anchor.shape[-2:]
        B = anchor.shape[0]
        device = anchor.device
        ans = torch.ones(B, self.convs[0].out_channels, target_h, target_w, device=device)

        target_h, target_w = anchor.shape[-2:]  # 获取目标高宽

        for i, x in enumerate(xs):
            if x.shape[-2:] != (target_h, target_w):
                x = F.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=True)

            x_conv = self.convs[i](x)
            ans = ans * x_conv

        return ans


class SaliencyAwareFusion(nn.Module):

    def __init__(self, in_dim, out_dim, num_features=4):
        super(SaliencyAwareFusion, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_features = num_features

        self.saliency_guide = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_features, 1, 1, 0),
            nn.Sigmoid()
        )

        self.feature_adapters = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_dim, in_dim // 4, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_dim // 4, in_dim, 1)
            ) for _ in range(num_features)
        ])

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_dim * num_features, out_dim * 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_dim * 2, out_dim, 3, 1, 1)
        )

        self.saliency_gate = nn.Sequential(
            nn.Conv2d(1, out_dim, 3, 1, 1),
            nn.Sigmoid()
        )

        if in_dim != out_dim:
            self.residual_adapter = nn.Conv2d(in_dim, out_dim, 1)
        else:
            self.residual_adapter = nn.Identity()

    def forward(self, feature_list, target_feature, saliency_map):

        target_size = target_feature.shape[-2:]

        aligned_features = []
        for i, feat in enumerate(feature_list):
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=True)

            adapted_feat = self.feature_adapters[i](feat)
            aligned_features.append(adapted_feat)

        if saliency_map.shape[-2:] != target_size:
            saliency_resized = F.interpolate(saliency_map, size=target_size, mode='bilinear', align_corners=True)
        else:
            saliency_resized = saliency_map

        attention_weights = self.saliency_guide(saliency_resized)  # [B, num_features, H, W]

        weighted_features = []
        for i, feat in enumerate(aligned_features):
            weight = attention_weights[:, i:i + 1, :, :]  # [B, 1, H, W]
            enhanced_weight = weight * (1 + saliency_resized * 0.5)
            weighted_feat = feat * enhanced_weight
            weighted_features.append(weighted_feat)

        concatenated = torch.cat(weighted_features, dim=1)  # [B, in_dim*num_features, H, W]

        fused = self.fusion_conv(concatenated)

        saliency_gate = self.saliency_gate(saliency_resized)
        enhanced_fused = fused * (1 + saliency_gate)

        residual = self.residual_adapter(target_feature)
        output = enhanced_fused + residual

        return output






class Generator(nn.Module):
    def __init__(self, conv_dim, norm_fun, act_fun, use_sn):
        super().__init__()

        self.spanet_1 = SaliencyGuidedAttention(conv_dim * 8)
        self.spanet_2 = SaliencyGuidedAttention(conv_dim * 4)
        self.spanet_3 = SaliencyGuidedAttention(conv_dim * 2)
        self.spanet_4 = SaliencyGuidedAttention(conv_dim * 1)
        self.spanet_5 = SaliencyGuidedAttention(3)

        self.encoder = EnhancedUNetEncoder(
            in_channels=3,
            base_channels=conv_dim,
            depth=4,  # 对应你的4个编码器层
            channel_multiplier=[1, 2, 4, 8],  # 对应你的倍数
            attention_type='se',
            norm_type=norm_fun,
            activation=act_fun,
            use_sn=use_sn,
            dropout_rate=0.1
        )


        self.upsample1 = ProgressiveUpsample(in_channels=conv_dim * 16, out_channels=conv_dim * 8, kernel_size=1,
                                             stride=1, padding=0, dilation=1, use_bias=True, use_sn=use_sn)
        self.upsample2 = ProgressiveUpsample(in_channels=conv_dim * 8, out_channels=conv_dim * 4, kernel_size=1,
                                             stride=1, padding=0, dilation=1, use_bias=True, use_sn=use_sn)
        self.upsample3 = ProgressiveUpsample(in_channels=conv_dim * 4, out_channels=conv_dim * 2, kernel_size=1,
                                             stride=1, padding=0, dilation=1, use_bias=True, use_sn=use_sn)
        self.upsample4 = ProgressiveUpsample(in_channels=conv_dim * 2, out_channels=conv_dim * 1, kernel_size=1,
                                             stride=1, padding=0, dilation=1, use_bias=True, use_sn=use_sn)


        self.dec2 = ConvBlock(conv_dim * 8, conv_dim * 4, 3, 1, 0, 1, True, norm_fun, act_fun, use_sn)
        self.dec3 = ConvBlock(conv_dim * 4, conv_dim * 2, 3, 1, 0, 1, True, norm_fun, act_fun, use_sn)
        self.dec4 = ConvBlock(conv_dim * 2, conv_dim * 1, 3, 1, 0, 1, True, norm_fun, act_fun, use_sn)
        self.output = nn.Sequential(
            SNConv(conv_dim * 1, conv_dim * 1, 3, 1, 0, 1, True, use_sn),
            SNConv(conv_dim * 1, 3, 3, 1, 0, 1, True, use_sn),
            nn.Sigmoid())


        self.res4 = EnhancedResBlock(in_channels=conv_dim * 8, out_channels=conv_dim * 8, kernel_size=3, stride=1,
                                     padding=1, dilation=1, use_bias=True, norm_fun=norm_fun, act_fun=act_fun,
                                     use_sn=use_sn)
        self.res3 = EnhancedResBlock(in_channels=conv_dim * 4, out_channels=conv_dim * 4, kernel_size=3, stride=1,
                                     padding=1, dilation=1, use_bias=True, norm_fun=norm_fun, act_fun=act_fun,
                                     use_sn=use_sn)
        self.res2 = EnhancedResBlock(in_channels=conv_dim * 2, out_channels=conv_dim * 2, kernel_size=3, stride=1,
                                     padding=1, dilation=1, use_bias=True, norm_fun=norm_fun, act_fun=act_fun,
                                     use_sn=use_sn)
        self.res1 = EnhancedResBlock(in_channels=conv_dim * 1, out_channels=conv_dim * 1, kernel_size=3, stride=1,
                                     padding=1, dilation=1, use_bias=True, norm_fun=norm_fun, act_fun=act_fun,
                                     use_sn=use_sn)


        self.deres1 = EnhancedResBlock(conv_dim * 8, conv_dim * 8, 3, 1, 1, 1, True, norm_fun, act_fun, use_sn)
        self.deres2 = EnhancedResBlock(conv_dim * 4, conv_dim * 4, 3, 1, 1, 1, True, norm_fun, act_fun, use_sn)
        self.deres3 = EnhancedResBlock(conv_dim * 2, conv_dim * 2, 3, 1, 1, 1, True, norm_fun, act_fun, use_sn)


    def forward(self, x):
        sod_map = self.preprocess_sod_map(produce_sodMaps(x), device=x.device)


        encoded_features, skip_connections = self.encoder(x)
        enc1_feat = skip_connections[1]  # 第一层特征
        enc2_feat = skip_connections[2]  # 第二层特征
        enc3_feat = skip_connections[3]  # 第三层特征
        enc4_feat = encoded_features  # 最终编码特征

        x1 = self.spanet_4(enc1_feat, sod_map)
        x2 = self.spanet_3(enc2_feat, sod_map)
        x3 = self.spanet_2(enc3_feat, sod_map)
        x4 = self.spanet_1(enc4_feat, sod_map)




        y2 = self.upsample2(x4)
        y2 = torch.cat([y2, x3], 1)
        y2 = self.dec2(y2)

        y3 = self.upsample3(y2)
        y3 = torch.cat([y3, x2], 1)
        y3 = self.dec3(y3)

        y4 = self.upsample4(y3)
        y4 = torch.cat([y4, x1], 1)
        y4 = self.dec4(y4)

        out = torch.clamp(self.output(y4 * x1) + x, 0.0, 1.0)

        return out, sod_map


    def preprocess_sod_map(self, sod_map_numpy, threshold=0.5, device='cuda'):
        binary_np = (sod_map_numpy >= threshold).astype(np.float32)  # 取 0.0 / 1.0


        if len(binary_np.shape) == 2:
            binary_np = binary_np[np.newaxis, np.newaxis, :, :]
        elif len(binary_np.shape) == 3:
            binary_np = binary_np[:, np.newaxis, :, :]  # shape (N, 1, H, W)

        tensor = torch.from_numpy(binary_np).to(device)

        return tensor




class EnhancedResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=1, dilation=0, use_bias=True,
                 norm_fun='BatchNorm', act_fun='RuLE', use_sn=False):
        super().__init__()
        self.conv1 = SpectralNorm(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                      padding=1, dilation=1, bias=use_bias),
            use_sn
        )
        self.norm1 = nn.InstanceNorm2d(out_channels)
        self.act = nn.LeakyReLU()

        self.conv2 = SpectralNorm(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                      padding=1, dilation=1, bias=use_bias),
            use_sn
        )
        self.norm2 = nn.InstanceNorm2d(out_channels)

        self.se = SEBlock(out_channels)  # 通道注意力集成

    def forward(self, x):
        identity = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.se(x)
        return identity + x





class BeginEdgeConv(nn.Module):
    def __init__(self):
        super(BeginEdgeConv, self).__init__()

        self.conv_layer1 = nn.Conv2d(3, 64, 3, 1, 1, bias=True)
        self.conv_layer2 = nn.Conv2d(64, 64, 3, 1, 1, bias=True)
        self.conv_layer3 = nn.Conv2d(64, 128, 3, 2, 1, bias=True)
        self.conv_layer4 = nn.Conv2d(128, 128, 3, 1, 1, bias=True)
        self.conv_layer5 = nn.Conv2d(128, 256, 3, 2, 1, bias=True)
        self.conv_layer6 = nn.Conv2d(256, 64, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=False)

        mutil.initialize_weights([self.conv_layer1, self.conv_layer2, self.conv_layer3,
                                  self.conv_layer4, self.conv_layer5, self.conv_layer6], 0.1)

    def forward(self, x):
        x = self.lrelu(self.conv_layer1(x))
        x = self.lrelu(self.conv_layer2(x))
        x = self.lrelu(self.conv_layer3(x))
        x = self.lrelu(self.conv_layer4(x))
        x = self.lrelu(self.conv_layer5(x))
        x = self.lrelu(self.conv_layer6(x))

        return x


class ResidualDenseBlock_5C(nn.Module):
    def __init__(self, nf=64, gc=32, bias=True):
        super(ResidualDenseBlock_5C, self).__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=False)

        mutil.initialize_weights([self.conv1, self.conv2, self.conv3, self.conv4, self.conv5], 0.1)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):

    def __init__(self, nf, gc=32):
        super(RRDB, self).__init__()
        self.RDB1 = ResidualDenseBlock_5C(nf, gc)
        self.RDB2 = ResidualDenseBlock_5C(nf, gc)
        self.RDB3 = ResidualDenseBlock_5C(nf, gc)

    def forward(self, x):
        out = self.RDB1(x)
        out = self.RDB2(out)
        out = self.RDB3(out)
        return out * 0.2 + x


class EESNRRDBNet(nn.Module):
    def __init__(self, in_nc, out_nc, nf, nb, gc=32):
        super(EESNRRDBNet, self).__init__()
        RRDB_block_f = functools.partial(RRDB, nf=nf, gc=gc)

        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1, bias=True)
        self.RRDB_trunk = mutil.make_layer(RRDB_block_f, nb)
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.upconv1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.HRconv = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1, bias=True)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=False)

    def forward(self, x):
        fea = self.conv_first(x)
        trunk = self.trunk_conv(self.RRDB_trunk(fea))
        fea = fea + trunk

        out = self.lrelu(self.conv_last(self.lrelu(self.HRconv(fea))))

        return out


class MaskConv(nn.Module):
    def __init__(self):
        super(MaskConv, self).__init__()

        self.conv_layer1 = nn.Conv2d(64, 64, 3, 1, 1, bias=True)
        self.conv_layer2 = nn.Conv2d(64, 128, 3, 1, 1, bias=True)
        self.conv_layer3 = nn.Conv2d(128, 256, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=False)

        mutil.initialize_weights([self.conv_layer1, self.conv_layer2, self.conv_layer3], 0.1)

    def forward(self, x):
        x = self.lrelu(self.conv_layer1(x))
        x = self.lrelu(self.conv_layer2(x))
        x = self.lrelu(self.conv_layer3(x))
        x = torch.sigmoid(x)

        return x


class FinalConv(nn.Module):
    def __init__(self):
        super(FinalConv, self).__init__()

        self.upconv1 = nn.Conv2d(256, 128, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(128, 128, 3, 1, 1, bias=True)
        self.HRconv = nn.Conv2d(128, 64, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=False)

    def forward(self, x):
        x = self.lrelu(self.upconv1(F.interpolate(x, scale_factor=2, mode='nearest')))
        x = self.lrelu(self.upconv2(F.interpolate(x, scale_factor=2, mode='nearest')))
        x = self.conv_last(self.lrelu(self.HRconv(x)))

        return x




class EESN(nn.Module):
    def __init__(self):
        super(EESN, self).__init__()
        self.beginEdgeConv = BeginEdgeConv()  # Output 64*64*64 input 3*64*64
        self.denseNet = EESNRRDBNet(64, 256, 64,
                                    5)  # RRDB densenet with 64 in kernel, 256 out kernel and 64 intermediate kernel, output: 256*64*64
        self.maskConv = MaskConv()  # Output 256*64*64
        self.finalConv = FinalConv()  # Output 3*256*256

    def forward(self, x):
        x_lap = kornia.filters.laplacian(x, 3)
        x1 = self.beginEdgeConv(x_lap)  # 处理输入图像的边缘特征，提取初步的边缘信息。
        x2 = self.denseNet(x1)  # 主要的特征提取和增强模块，使用 RRDB (Residual in Residual Dense Block) 结构实现高效的特征学习。
        x3 = self.maskConv(x1)  # 提取掩模特征，用于进一步修正和增强从 EESNRRDBNet 提取的特征。
        x4 = x3 * x2 + x2
        x_learned_lap = self.finalConv(x4)  # 将特征图转换为最终输出图像

        return x_learned_lap, x_lap


class Generator_EESN(nn.Module):
    def __init__(self, g_conv_dim, g_norm_fun, g_act_fun, g_use_sn):
        super(Generator_EESN, self).__init__()
        self.netG = Generator(g_conv_dim, g_norm_fun, g_act_fun, g_use_sn)  # 生成网络G

    def forward(self, x):
        x_base, binary_map = self.netG(x)

        return x_base, x, binary_map


    def color_correct(self, x):
        x_hwc = x.permute(0, 2, 3, 1)  # 转换为 (B, H, W, C)

        processed_images = []
        for i in range(x_hwc.shape[0]):
            img_hwc = x_hwc[i]  # 获取第 i 张图像，形状为 (H, W, C)
            processed_img_hwc = CCCBLSHZ(img_hwc)  # 模块处理

            restored_image_pil = Image.fromarray((processed_img_hwc.cpu().numpy() * 255).astype(np.uint8))
            restored_image_pil.save("restored_image.jpg")

            processed_images.append(processed_img_hwc)

        processed_images = torch.stack(processed_images)  # 形状为 (B, H, W, C)
        processed_images_bchw = processed_images.permute(0, 3, 1, 2)  # 还原为 (B, C, H, W)

        return processed_images_bchw


class res(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=1, dilation=0, use_bias=True,
                 norm_fun='BatchNorm', act_fun='RuLE', use_sn=False):
        super(res, self).__init__()
        main = []
        main.append(SpectralNorm(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                      padding=1, dilation=1, bias=use_bias), use_sn))
        main.append(nn.LeakyReLU())
        self.main = nn.Sequential(*main)

    def forward(self, input):
        x = input
        y1 = self.main(x)
        y = self.main(y1) + input

        output = y
        return output


class SNConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, use_bias, use_sn):
        super(SNConv, self).__init__()
        self.padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.main = nn.Sequential(
            nn.ReflectionPad2d(self.padding),
            SpectralNorm(
                nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                          padding=0, dilation=dilation, bias=use_bias), use_sn),
        )

    def forward(self, x):
        return self.main(x)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, use_bias, norm_fun, act_fun,
                 use_sn):
        super(ConvBlock, self).__init__()
        self.padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        main = []

        main.append(nn.ReflectionPad2d(self.padding))
        main.append(SpectralNorm(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                      padding=0, dilation=dilation, bias=use_bias), use_sn))
        norm_fun = get_norm_fun(norm_fun)
        main.append(norm_fun(out_channels))
        main.append(get_act_fun(act_fun))
        self.main = nn.Sequential(*main)

    def forward(self, x):
        return self.main(x)


class Discriminator(nn.Module):
    def __init__(self, conv_dim, norm_fun, act_fun, use_sn, adv_loss_type):
        super(Discriminator, self).__init__()

        d_1 = [dis_conv_block(in_channels=3, out_channels=conv_dim, kernel_size=7, stride=2, padding=3, dilation=1,
                              use_bias=True, norm_fun=norm_fun, act_fun=act_fun, use_sn=use_sn)]
        d_1_pred = [
            dis_pred_conv_block(in_channels=conv_dim, out_channels=1, kernel_size=7, stride=1, padding=3, dilation=1,
                                use_bias=False, type=adv_loss_type)]

        d_2 = [dis_conv_block(in_channels=conv_dim, out_channels=conv_dim * 2, kernel_size=7, stride=2, padding=3,
                              dilation=1, norm_fun=norm_fun, use_bias=True, act_fun=act_fun, use_sn=use_sn)]
        d_2_pred = [dis_pred_conv_block(in_channels=conv_dim * 2, out_channels=1, kernel_size=7, stride=1, padding=3,
                                        dilation=1, use_bias=False, type=adv_loss_type)]

        d_3 = [dis_conv_block(in_channels=conv_dim * 2, out_channels=conv_dim * 4, kernel_size=7, stride=2, padding=3,
                              dilation=1, use_bias=True, norm_fun=norm_fun, act_fun=act_fun, use_sn=use_sn)]
        d_3_pred = [dis_pred_conv_block(in_channels=conv_dim * 4, out_channels=1, kernel_size=7, stride=1, padding=3,
                                        dilation=1, use_bias=False, type=adv_loss_type)]

        d_4 = [dis_conv_block(in_channels=conv_dim * 4, out_channels=conv_dim * 8, kernel_size=5, stride=2, padding=2,
                              dilation=1, use_bias=True, norm_fun=norm_fun, act_fun=act_fun, use_sn=use_sn)]
        d_4_pred = [dis_pred_conv_block(in_channels=conv_dim * 8, out_channels=1, kernel_size=5, stride=1, padding=2,
                                        dilation=1, use_bias=False, type=adv_loss_type)]

        d_5 = [dis_conv_block(in_channels=conv_dim * 8, out_channels=conv_dim * 16, kernel_size=5, stride=2, padding=2,
                              dilation=1, use_bias=True, norm_fun=norm_fun, act_fun=act_fun, use_sn=use_sn)]
        d_5_pred = [dis_pred_conv_block(in_channels=conv_dim * 16, out_channels=1, kernel_size=5, stride=1, padding=2,
                                        dilation=1, use_bias=False, type=adv_loss_type)]

        self.d1 = nn.Sequential(*d_1)
        self.d1_pred = nn.Sequential(*d_1_pred)
        self.d2 = nn.Sequential(*d_2)
        self.d2_pred = nn.Sequential(*d_2_pred)
        self.d3 = nn.Sequential(*d_3)
        self.d3_pred = nn.Sequential(*d_3_pred)
        self.d4 = nn.Sequential(*d_4)
        self.d4_pred = nn.Sequential(*d_4_pred)
        self.d5 = nn.Sequential(*d_5)
        self.d5_pred = nn.Sequential(*d_5_pred)

    def forward(self, x):
        ds1 = self.d1(x)
        ds1_pred = self.d1_pred(ds1)

        ds2 = self.d2(ds1)
        ds2_pred = self.d2_pred(ds2)

        ds3 = self.d3(ds2)
        ds3_pred = self.d3_pred(ds3)

        ds4 = self.d4(ds3)
        ds4_pred = self.d4_pred(ds4)

        ds5 = self.d5(ds4)
        ds5_pred = self.d5_pred(ds5)

        return [ds1_pred, ds2_pred, ds3_pred, ds4_pred, ds5_pred]


def dis_conv_block(in_channels, out_channels, kernel_size, stride, padding, dilation, use_bias, norm_fun, act_fun,
                   use_sn):
    padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
    main = []
    main.append(nn.ReflectionPad2d(padding))
    main.append(SpectralNorm(
        nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=0,
                  dilation=dilation, bias=use_bias), use_sn))
    norm_fun = get_norm_fun(norm_fun)
    main.append(norm_fun(out_channels))
    main.append(get_act_fun(act_fun))
    main = nn.Sequential(*main)
    return main


def dis_pred_conv_block(in_channels, out_channels, kernel_size, stride, padding, dilation, use_bias, type):
    padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
    main = []
    main.append(nn.ReflectionPad2d(padding))
    main.append(
        nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=0,
                  dilation=dilation, bias=use_bias))
    if type in ['ls', 'rals']:
        main.append(nn.Sigmoid())
    elif type in ['hinge', 'rahinge']:
        main.append(nn.Tanh())
    else:
        raise NotImplementedError("Adversarial loss [{}] is not found".format(type))
    main = nn.Sequential(*main)
    return main


def SpectralNorm(module, mode=True):
    if mode:
        return nn.utils.spectral_norm(module)
    return module


class Interpolate(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super(Interpolate, self).__init__()
        self.interp = nn.functional.interpolate
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        out = self.interp(x, scale_factor=self.scale_factor, mode=self.mode, align_corners=self.align_corners)
        return out


def calc_mean_std(feat, eps=1e-5):
# eps is a small value added to the variance to avoid divide-by-zero.
    size = feat.data.size()
    assert (len(size) == 4)
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std


class GAM(nn.Module):

    def __init__(self, in_nc, out_nc, reduction=4, bias=False, use_sn=False, norm=False):
        super(GAM, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_nc, out_channels=in_nc // reduction, kernel_size=1, stride=1, bias=bias, padding=0,
                      dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=in_nc // reduction, out_channels=out_nc, kernel_size=1, stride=1, bias=bias,
                      padding=0, dilation=1),
        )
        self.fuse = nn.Sequential(
            SpectralNorm(
                nn.Conv2d(in_channels=in_nc * 2, out_channels=out_nc, kernel_size=1, stride=1, bias=True, padding=0,
                          dilation=1), use_sn),
        )

        self.in_norm = nn.InstanceNorm2d(out_nc)
        self.norm = norm

    def forward(self, x):
        x_mean, x_std = calc_mean_std(x)
        out1 = self.conv(x_mean)
        out2 = self.conv(x_std)
        out = self.fuse(torch.cat([x, (out1.expand_as(x) * x) + (out2.expand_as(x) * x)], dim=1))
        if self.norm:
            out = self.in_norm(out)
        return out


class Swish(nn.Module):
    def __init__(self):
        super(Swish, self).__init__()
        self.s = nn.Sigmoid()

    def forward(self, x):
        return x * self.s(x)


def get_act_fun(act_fun_type='LeakyReLU'):
    if isinstance(act_fun_type, str):
        if act_fun_type == 'LeakyReLU':
            return nn.LeakyReLU(0.2, inplace=True)
        elif act_fun_type == 'ReLU':
            return nn.ReLU(inplace=True)
        elif act_fun_type == 'Swish':
            return Swish()
        elif act_fun_type == 'SELU':
            return nn.SELU(inplace=True)
        elif act_fun_type == 'none':
            return nn.Sequential()
        else:
            raise NotImplementedError('activation function [%s] is not found' % act_fun_type)
    else:
        return act_fun_type()


class Identity(nn.Module):
    def forward(self, x):
        return x


def get_norm_fun(norm_fun_type='none'):
    if norm_fun_type == 'BatchNorm':
        norm_fun = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_fun_type == 'InstanceNorm':
        norm_fun = functools.partial(nn.InstanceNorm2d, affine=True, track_running_stats=True)
    elif norm_fun_type == 'LayerNorm':
        norm_fun = functools.partial(nn.LayerNorm, affine=True, track_running_stats=True)
    elif norm_fun_type == 'none':
        norm_fun = lambda x: Identity()
    else:
        raise NotImplementedError('normalization function [%s] is not found' % norm_fun_type)
    return norm_fun
