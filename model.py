import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone import build_resnet


class CenterNetHead(nn.Module):
    """Three stride-2 deconvs with lateral skip connections (stride 32 -> 4), then three prediction heads."""

    def __init__(self, in_channels, num_classes, skip_channels, head_channels=256, prior=0.1):
        super().__init__()
        self.deconvs = nn.ModuleList()
        self.laterals = nn.ModuleList()
        self.bns = nn.ModuleList()
        ch = in_channels
        for skip in skip_channels:
            self.deconvs.append(nn.ConvTranspose2d(ch, 256, kernel_size=4, stride=2, padding=1, bias=False))
            self.laterals.append(nn.Conv2d(skip, 256, kernel_size=1))
            self.bns.append(nn.BatchNorm2d(256))
            ch = 256

        def head(out):
            return nn.Sequential(nn.Conv2d(256, head_channels, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(head_channels, out, 1))

        self.heatmap_head = head(num_classes)
        self.wh_head = head(2)
        self.offset_head = head(2)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for h in (self.heatmap_head, self.wh_head, self.offset_head):
            nn.init.normal_(h[-1].weight, std=0.001)
        # Focal-loss prior: start with p = prior everywhere (bias = -2.19 for 0.1), as in the paper.
        nn.init.constant_(self.heatmap_head[-1].bias, -math.log((1 - prior) / prior))

    def forward(self, x, skips):
        for deconv, lateral, bn, skip in zip(self.deconvs, self.laterals, self.bns, skips):
            x = F.relu(bn(deconv(x) + lateral(skip)), inplace=True)
        return {
            "heatmap": self.heatmap_head(x),  # logits; sigmoid is applied in the loss / decoder (in fp32)
            "wh": self.wh_head(x),
            "offset": self.offset_head(x),
        }


class CenterNet(nn.Module):
    def __init__(self, backbone="resnet18", num_classes=80):
        super().__init__()
        self.backbone = build_resnet(backbone)
        self.backbone.fc = nn.Identity()  # classification head unused
        w = self.backbone.widths
        self.head = CenterNetHead(w[3], num_classes, skip_channels=[w[2], w[1], w[0]])

    def forward(self, x):
        s1, s2, s3, s4 = self.backbone.forward_features(x)
        return self.head(s4, [s3, s2, s1])

    def load_backbone(self, state_dict):
        """Load ImageNet-pretrained ResNet weights (fc.* is dropped). Returns the number of loaded tensors."""
        sd = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
        missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith("fc.")]
        if missing or unexpected:
            raise ValueError(f"backbone checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        return len(sd)


def heatmap_prob(logits):
    return torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)


if __name__ == "__main__":
    model = CenterNet("resnet18").eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 512, 512))
    for k, v in out.items():
        print(k, tuple(v.shape))  # heatmap (1, 80, 128, 128), wh/offset (1, 2, 128, 128)
