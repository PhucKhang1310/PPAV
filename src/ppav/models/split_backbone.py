"""Split ResNet-18 and MobileNetV2 backbones with configurable cut layer k and bottleneck."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision import models

from ppav.config import ModelConfig

from .aux_network import AmpereAuxHead


@dataclass
class SplitModelPair:
    """Client feature extractor, Ampere auxiliary head, and server tail classifier."""

    client_net: nn.Module
    aux_head: nn.Module
    server_net: nn.Module
    activation_shape: tuple[int, ...]
    activation_dim: int


def _build_resnet18_split(
    cut_layer: int,
    num_classes: int,
    bottleneck_channels: int | None,
) -> tuple[nn.Module, nn.Module]:
    backbone = models.resnet18(weights=None, num_classes=num_classes)
    # CIFAR-10 stem adaptation (preserves 32x32 spatial resolution)
    backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    backbone.maxpool = nn.Identity()

    stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)

    if cut_layer == 1:
        client_blocks: list[nn.Module] = [stem, backbone.layer1]
        server_blocks: list[nn.Module] = [backbone.layer2, backbone.layer3, backbone.layer4]
        cut_channels = 64
    elif cut_layer == 2:
        client_blocks = [stem, backbone.layer1, backbone.layer2]
        server_blocks = [backbone.layer3, backbone.layer4]
        cut_channels = 128
    elif cut_layer == 3:
        client_blocks = [stem, backbone.layer1, backbone.layer2, backbone.layer3]
        server_blocks = [backbone.layer4]
        cut_channels = 256
    else:
        raise ValueError(f"Unsupported cut_layer for resnet18: {cut_layer}")

    if bottleneck_channels is not None:
        client_blocks.append(
            nn.Sequential(
                nn.Conv2d(cut_channels, bottleneck_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(bottleneck_channels),
                nn.ReLU(inplace=True),
            )
        )
        server_blocks.insert(
            0,
            nn.Sequential(
                nn.Conv2d(bottleneck_channels, cut_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(cut_channels),
                nn.ReLU(inplace=True),
            ),
        )

    server_blocks.extend([backbone.avgpool, nn.Flatten(), backbone.fc])
    return nn.Sequential(*client_blocks), nn.Sequential(*server_blocks)


def _build_mobilenet_v2_split(
    cut_layer: int,
    num_classes: int,
    bottleneck_channels: int | None,
) -> tuple[nn.Module, nn.Module]:
    backbone = models.mobilenet_v2(weights=None, num_classes=num_classes)
    # CIFAR-10 adaptation: avoid aggressive initial downsampling
    backbone.features[0][0].stride = (1, 1)

    split_map = {1: 4, 2: 7, 3: 14}
    if cut_layer not in split_map:
        raise ValueError(f"Unsupported cut_layer for mobilenet_v2: {cut_layer}")
    split_idx = split_map[cut_layer]

    client_features = list(backbone.features[:split_idx])
    server_features = list(backbone.features[split_idx:])

    # Infer channel count at split boundary
    probe_client = nn.Sequential(*client_features)
    probe_client.eval()
    with torch.no_grad():
        cut_channels = int(probe_client(torch.zeros(1, 3, 32, 32)).shape[1])

    if bottleneck_channels is not None:
        client_features.append(
            nn.Sequential(
                nn.Conv2d(cut_channels, bottleneck_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(bottleneck_channels),
                nn.ReLU6(inplace=True),
            )
        )
        server_features.insert(
            0,
            nn.Sequential(
                nn.Conv2d(bottleneck_channels, cut_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(cut_channels),
                nn.ReLU6(inplace=True),
            ),
        )

    server_blocks: list[nn.Module] = server_features + [
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        backbone.classifier,
    ]
    return nn.Sequential(*client_features), nn.Sequential(*server_blocks)


def build_split_model(
    cfg: ModelConfig,
    num_classes: int = 10,
    input_shape: tuple[int, int, int] = (3, 32, 32),
) -> SplitModelPair:
    """Build client_net, Ampere auxiliary head, and server_net with exact shape probing."""
    if cfg.backbone == "resnet18":
        client_net, server_net = _build_resnet18_split(
            cut_layer=cfg.cut_layer,
            num_classes=num_classes,
            bottleneck_channels=cfg.bottleneck_channels,
        )
    elif cfg.backbone == "mobilenet_v2":
        client_net, server_net = _build_mobilenet_v2_split(
            cut_layer=cfg.cut_layer,
            num_classes=num_classes,
            bottleneck_channels=cfg.bottleneck_channels,
        )
    else:
        raise ValueError(f"Unsupported backbone: {cfg.backbone}")

    client_net.eval()
    with torch.no_grad():
        sample_out = client_net(torch.zeros(1, *input_shape))
    act_shape = tuple(int(d) for d in sample_out.shape[1:])
    act_dim = int(sample_out[0].numel())
    in_channels = int(act_shape[0])

    aux_head = AmpereAuxHead(
        in_channels=in_channels,
        num_classes=num_classes,
        hidden_dim=cfg.aux_hidden_dim,
        pool_size=cfg.aux_pool_size,
    )

    return SplitModelPair(
        client_net=client_net,
        aux_head=aux_head,
        server_net=server_net,
        activation_shape=act_shape,
        activation_dim=act_dim,
    )


def build_full_model(cfg: ModelConfig, num_classes: int = 10) -> nn.Module:
    """Build the exact unsplit CIFAR-adapted backbone for standard FedAvg baselines."""
    if cfg.backbone == "resnet18":
        backbone = models.resnet18(weights=None, num_classes=num_classes)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        return backbone
    if cfg.backbone == "mobilenet_v2":
        backbone = models.mobilenet_v2(weights=None, num_classes=num_classes)
        backbone.features[0][0].stride = (1, 1)
        return backbone
    raise ValueError(f"Unsupported backbone: {cfg.backbone}")
