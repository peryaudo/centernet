"""ResNet backbones (He et al. 2015), used both for ImageNet pretraining and as the CenterNet backbone.

Vendored from the peryaudo/resnet submodule and fixed:
- the stem now applies BN + ReLU in forward (the original skipped both),
- ResNet-50 uses the standard 256/512/1024/2048 stage widths (stride on the 3x3 conv),
- residual projection convs have no bias (BN follows them).
"""
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + identity)

    def last_bn(self):
        return self.bn2


class Bottleneck(nn.Module):
    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        mid = out_ch // 4
        self.conv1 = nn.Conv2d(in_ch, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, out_ch, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        return self.relu(x + identity)

    def last_bn(self):
        return self.bn3


class ResNet(nn.Module):
    def __init__(self, block, widths, depths, num_classes=1000, zero_init_residual=True):
        super().__init__()
        self.widths = widths
        self.conv = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        stages, in_ch = [], 64
        for i, (w, d) in enumerate(zip(widths, depths)):
            blocks = [block(in_ch, w, 1 if i == 0 else 2)] + [block(w, w, 1) for _ in range(d - 1)]
            stages.append(nn.Sequential(*blocks))
            in_ch = w
        self.stages = nn.ModuleList(stages)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[-1], num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, (BasicBlock, Bottleneck)):
                    nn.init.zeros_(m.last_bn().weight)

    def forward_features(self, x):
        """Returns the outputs of the four stages (strides 4, 8, 16, 32)."""
        x = self.maxpool(self.relu(self.bn(self.conv(x))))
        feats = []
        for s in self.stages:
            x = s(x)
            feats.append(x)
        return feats

    def forward(self, x):
        x = self.forward_features(x)[-1]
        return self.fc(torch.flatten(self.avgpool(x), 1))


def build_resnet(arch, num_classes=1000):
    if arch == "resnet18":
        return ResNet(BasicBlock, [64, 128, 256, 512], [2, 2, 2, 2], num_classes)
    if arch == "resnet34":
        return ResNet(BasicBlock, [64, 128, 256, 512], [3, 4, 6, 3], num_classes)
    if arch == "resnet50":
        return ResNet(Bottleneck, [256, 512, 1024, 2048], [3, 4, 6, 3], num_classes)
    raise ValueError(f"unsupported arch: {arch}")
