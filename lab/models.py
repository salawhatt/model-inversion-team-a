"""Архитектуры и загрузка обменного пакета state_dict + meta.json."""

from pathlib import Path
import json

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision import models


class SmallCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(4),
        )
        self.flatten = nn.Flatten()
        self.penultimate = nn.Sequential(nn.Linear(256 * 4 * 4, 512), nn.ReLU(inplace=True), nn.Dropout(0.3))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x, return_embedding=False):
        x = self.flatten(self.features(x))
        emb = self.penultimate(x)
        out = self.classifier(emb)
        return (out, emb) if return_embedding else out


class ImportedResNet18(nn.Module):
    def __init__(self, num_classes=5, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, return_embedding=False):
        x = (x - self.mean) / self.std
        if not return_embedding:
            return self.backbone(x)
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer4(net.layer3(net.layer2(net.layer1(x))))
        emb = torch.flatten(net.avgpool(x), 1)
        return net.fc(emb), emb


def canonical_model_name(name):
    key = str(name).lower().replace("-", "").replace("_", "")
    if key in {"smallcnn", "cnn"}:
        return "smallcnn"
    if key in {"resnet18", "importedresnet18", "resnet"}:
        return "resnet18"
    raise ValueError(f"Неизвестная архитектура: {name}; выберите smallcnn или resnet18")


def fuse_model_bn(model):
    """Сливает Conv+BN, включая все downsample в ResNet; модель должна быть eval."""
    if model.training:
        raise ValueError("Перед слиянием BatchNorm вызовите model.eval()")
    for child in model.children():
        fuse_model_bn(child)
    children = list(model.named_children())
    for (conv_name, conv), (bn_name, bn) in zip(children, children[1:]):
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            setattr(model, conv_name, fuse_conv_bn_eval(conv, bn))
            setattr(model, bn_name, nn.Identity())
    return model


def build_model(name, meta=None, pretrained=True):
    meta = dict(meta or {})
    name = canonical_model_name(name)
    num_classes = int(meta.get("num_classes", 5))
    if num_classes != 5:
        raise ValueError("В этой лабораторной num_classes должен быть равен 5")
    model = SmallCNN(num_classes) if name == "smallcnn" else ImportedResNet18(num_classes, pretrained)
    fused = bool(meta.get("fuse_bn", meta.get("defenses", {}).get("fuse_bn", False)))
    if fused:
        fuse_model_bn(model.eval())
    return model


def load_handoff(path, device="cpu"):
    path = Path(path)
    if path.is_file():
        path = path.parent
    with (path / "meta.json").open(encoding="utf-8") as stream:
        meta = json.load(stream)
    name = meta.get("model_name", meta.get("architecture"))
    if name is None:
        raise ValueError("В meta.json не указана архитектура")
    if int(meta.get("img_size", 64)) != 64:
        raise ValueError("Ожидается img_size=64")
    # Веса уже находятся в handoff: загрузка не обращается к ImageNet/интернету.
    model = build_model(name, meta, pretrained=False)
    weights = torch.load(path / "weights.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.to(device=device, dtype=torch.float32).eval()
    return model, meta

