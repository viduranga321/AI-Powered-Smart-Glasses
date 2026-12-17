import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                      padding=kernel_size // 2, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels), nn.SiLU()
        )
    def forward(self, x):
        return self.block(x)

class DSResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(channels, channels, 3, groups=channels),
            ConvBNAct(channels, channels, 1)
        )
    def forward(self, x):
        return x + self.block(x)

class CNNStage(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks=1):
        super().__init__()
        self.stage = nn.Sequential(
            ConvBNAct(in_channels, out_channels, 3, stride=2),
            *[DSResidualBlock(out_channels) for _ in range(num_blocks)]
        )
    def forward(self, x):
        return self.stage(x)

class CustomCNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvBNAct(3, 32, 3, stride=2)
        self.stage1 = CNNStage(32, 64, 1)
        self.stage2 = CNNStage(64, 128, 2)
        self.stage3 = CNNStage(128, 256, 2)
        self.stage4 = CNNStage(256, 384, 2)
    def forward(self, x):
        x = self.stage1(self.stem(x))
        f8 = self.stage2(x)
        f16 = self.stage3(f8)
        f32 = self.stage4(f16)
        return f8, f16, f32

class CustomFPN(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.lat32 = nn.Conv2d(384, channels, 1)
        self.lat16 = nn.Conv2d(256, channels, 1)
        self.lat8 = nn.Conv2d(128, channels, 1)
        self.ref32 = ConvBNAct(channels, channels, 3)
        self.ref16 = ConvBNAct(channels, channels, 3)
        self.ref8 = ConvBNAct(channels, channels, 3)
    def forward(self, features):
        f8, f16, f32 = features
        p32 = self.lat32(f32)
        p16 = self.lat16(f16) + F.interpolate(p32, size=f16.shape[-2:], mode="nearest")
        p8 = self.lat8(f8) + F.interpolate(p16, size=f8.shape[-2:], mode="nearest")
        return self.ref8(p8), self.ref16(p16), self.ref32(p32)

class DetectionHead(nn.Module):
    def __init__(self, in_channels=128, num_classes=6, num_anchors=3):
        super().__init__()
        self.head = nn.Sequential(
            ConvBNAct(in_channels, in_channels, 3),
            nn.Conv2d(in_channels, num_anchors * (5 + num_classes), 1)
        )
    def forward(self, x):
        return self.head(x)

class CustomCNNDetector(nn.Module):
    def __init__(self, num_classes=6, num_anchors=3):
        super().__init__()
        self.backbone = CustomCNNBackbone()
        self.fpn = CustomFPN()
        self.heads = nn.ModuleList([
            DetectionHead(128, num_classes, num_anchors) for _ in range(3)
        ])
    def forward(self, x):
        features = self.fpn(self.backbone(x))
        return [head(feature) for head, feature in zip(self.heads, features)]

def decode_predictions(predictions, anchors, strides=(8, 16, 32)):
    outputs = []
    for scale_idx, raw in enumerate(predictions):
        b, _, h, w = raw.shape
        p = raw.view(b, 3, 11, h, w).permute(0, 1, 3, 4, 2).contiguous()
        yy, xx = torch.meshgrid(torch.arange(h, device=raw.device),
                                torch.arange(w, device=raw.device), indexing="ij")
        grid = torch.stack((xx, yy), -1).float()[None, None]
        xy = (p[..., :2].sigmoid() + grid) * strides[scale_idx]
        wh = p[..., 2:4].clamp(-10, 10).exp() * anchors[scale_idx][None, :, None, None, :]
        boxes = torch.cat((xy - wh / 2, xy + wh / 2), -1)
        outputs.append(torch.cat((boxes, p[..., 4:5].sigmoid(), p[..., 5:].sigmoid()), -1))
    return outputs

