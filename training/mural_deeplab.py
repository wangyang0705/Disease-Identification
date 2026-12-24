"""Binary DeepLabV3 with the ImageNet ResNet18 backbone used by the mural U-Net."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.models.segmentation.deeplabv3 import DeepLabHead


ARCHITECTURE = "deeplabv3_resnet18_os16_binary"


class BinaryDeepLabV3(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # Keep layer4 at output stride 16. Dilation restores the receptive field
        # after the first convolution in the block that previously downsampled.
        first, second = backbone.layer4
        first.conv1.stride = first.downsample[0].stride = (1, 1)
        for conv in (first.conv2, second.conv1, second.conv2):
            conv.padding = conv.dilation = (2, 2)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])
        self.head = DeepLabHead(512, 1, atrous_rates=(6, 12, 18))
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, rgb):
        features = self.encoder((rgb.float() / 255 - self.mean) / self.std)
        logits = self.head(features)
        return F.interpolate(logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
