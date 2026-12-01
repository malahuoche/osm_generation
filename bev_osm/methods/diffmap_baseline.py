"""Full ResNet18 BEV baseline architecture used by HDMapNet/DiffMap.

Architecture reference: Tsinghua-MARS-Lab/HDMapNet, model/base.py::BevEncode
https://github.com/Tsinghua-MARS-Lab/HDMapNet/blob/main/model/base.py
Implemented here from torchvision ResNet18 operators. The reference retains
layer1..3 and has no maxpool or layer4: adding a classification ResNet tail
would not reproduce its BEV decoder. Each of the three tasks has a complete
independent upsampling branch. Unlike the reference's forward-path typo, the
direction branch actually uses its declared direction decoder.

Task adaptations: 128-channel MIA BEV, six overlapping semantic categories,
right/bottom padding for arbitrary metric grid sizes, then exact cropping.
"""
import torch
from torch import nn
from torch.nn import functional as F


class _BEVTaskDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        modules = []
        for cin in (320, 256):
            modules.extend((nn.Conv2d(cin, 256, 3, padding=1, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(inplace=True)))
        self.merge = nn.Sequential(*modules)
        self.output = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.Conv2d(128, channels, 1))

    def forward(self, high, low):
        high = F.interpolate(high, scale_factor=4, mode="bilinear", align_corners=True)
        merged = self.merge(torch.cat((low, high), dim=1))
        return self.output(F.interpolate(merged, scale_factor=2,
            mode="bilinear", align_corners=True))


class FullBEVBaseline(nn.Module):
    def __init__(self, input_channels=128):
        super().__init__()
        from torchvision.models import resnet18
        trunk = resnet18(weights=None, zero_init_residual=True)
        self.stem = nn.Sequential(nn.Conv2d(input_channels, 64, 7, stride=2,
            padding=3, bias=False), trunk.bn1, trunk.relu)
        self.layer1, self.layer2, self.layer3 = trunk.layer1, trunk.layer2, trunk.layer3
        self.decoders = nn.ModuleDict({name: _BEVTaskDecoder(channels)
            for name, channels in (("semantic", 6), ("instance", 16), ("direction", 37))})

    def forward(self, bev):
        h, w = bev.shape[-2:]
        padded = F.pad(bev, (0, (-w) % 8, 0, (-h) % 8))
        low = self.layer1(self.stem(padded))
        high = self.layer3(self.layer2(low))
        return {name: decoder(high, low)[..., :h, :w]
            for name, decoder in self.decoders.items()}
