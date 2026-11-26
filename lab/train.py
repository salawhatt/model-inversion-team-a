"""Обучение Blue и сохранение пакета для Red без секретных изображений."""

from pathlib import Path
import copy
import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import seed_everything
from .models import ImportedResNet18, canonical_model_name, fuse_model_bn


@torch.no_grad()
def evaluate_clean(model, dataset, device="cpu"):
    model.eval()
    images = dataset.get_originals().to(device=device, dtype=torch.float32)
    labels = torch.arange(len(images), device=device)
    logits = model(images)
    loss = nn.functional.cross_entropy(logits, labels).item()
    acc = (logits.argmax(1) == labels).float().mean().item()
    confidence = logits.softmax(1).gather(1, labels[:, None]).squeeze(1).cpu().tolist()
    return {"loss": loss, "acc": acc, "confidence": confidence}


def train_model(model, dataset, epochs=30, batch_size=5, lr=1e-3, device="cpu",
                finetune_bn=True, label_smoothing=0.0, weight_decay=0.0,
                max_epochs=None, seed=42, verbose=True, min_epochs=6,
                balanced_batches=True):
    """Проверяет запоминание на чистых изображениях в eval(), а не на train-батчах.

    epochs — начальный бюджет. Если нужно, обучение продолжается до max_epochs.
    Невыполнение 100% после этого лимита считается ошибкой проверки.
    """
    epochs = int(epochs)
    max_epochs = int(max_epochs) if max_epochs is not None else max(epochs, 150)
    if epochs < 1 or max_epochs < epochs:
        raise ValueError("Требуется 1 <= epochs <= max_epochs")
    if not 0 <= label_smoothing < 1 or weight_decay < 0:
        raise ValueError("Некорректные параметры регуляризации")
    seed_everything(seed)
    model.to(device=device, dtype=torch.float32)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=True, num_workers=0,
                        generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    history = {"loss": [], "acc": [], "train_acc": [], "eval_loss": []}
    frozen_bn = not bool(finetune_bn)
    for epoch in range(1, max_epochs + 1):
        if balanced_batches:
            if batch_size != len(dataset.images):
                raise ValueError("Сбалансированный режим требует батч из всех пяти классов")
            # Перемешиваем порядок внутри каждого полного набора, а не его
            # повторы между собой: в каждом батче ровно по одному классу.
            batches = [(torch.randperm(len(dataset.images), generator=generator)
                        + repeat * len(dataset.images)).tolist()
                       for repeat in range(dataset.repeats)]
            loader = DataLoader(dataset, batch_sampler=batches, num_workers=0)
        model.train()
        if frozen_bn:
            # model.train() переключает дочерние модули обратно, поэтому повторяем это каждую эпоху.
            for layer in model.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        total_loss = 0.0
        correct = total = 0
        for images, labels in loader:
            images = images.to(device=device, dtype=torch.float32)
            labels = labels.to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("При обучении получен нечисловой loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(images)
        scheduler.step()
        clean = evaluate_clean(model, dataset, device)
        history["loss"].append(total_loss / total)
        history["train_acc"].append(correct / total)
        history["acc"].append(clean["acc"])
        history["eval_loss"].append(clean["loss"])
        if verbose and (epoch == 1 or epoch % 5 == 0 or clean["acc"] == 1.0):
            print(f"Эпоха {epoch}/{max_epochs}: loss={total_loss / total:.5f}, "
                  f"train_acc={correct / total:.0%}, clean_eval_acc={clean['acc']:.0%}", flush=True)
        if clean["acc"] == 1.0 and epoch >= min(int(min_epochs), max_epochs):
            break
        if epoch == epochs and verbose:
            print(f"Начальный бюджет {epochs} эпох исчерпан; продолжаем до 100% (лимит {max_epochs})", flush=True)
    model.eval()
    history["epochs_run"] = len(history["loss"])
    history["final_accuracy"] = clean["acc"]
    history["final_confidence"] = clean["confidence"]
    history["finetune_bn"] = bool(finetune_bn)
    history["label_smoothing"] = float(label_smoothing)
    history["weight_decay"] = float(weight_decay)
    history["augment"] = bool(dataset.augment)
    history["balanced_batches"] = bool(balanced_batches)
    if clean["acc"] != 1.0:
        raise RuntimeError(f"Модель не запомнила все изображения за {max_epochs} эпох: "
                           f"clean_eval_acc={clean['acc']:.1%}")
    return history


def save_handoff(model, path, meta):
    """Сохраняет только state_dict и метаданные; оригиналы сохраняет вызывающий Blue."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.eval()
    exported = copy.deepcopy(model).cpu().eval()
    metadata = copy.deepcopy(dict(meta))
    inferred_name = "resnet18" if isinstance(model, ImportedResNet18) else "smallcnn"
    name = canonical_model_name(metadata.get("model_name", metadata.get("architecture", inferred_name)))
    defense = dict(metadata.get("defenses", {}))
    for key, default in [("fuse_bn", False), ("label_smoothing", 0.0), ("weight_decay", 0.0), ("augment", False)]:
        defense[key] = metadata.get(key, defense.get(key, default))
        metadata[key] = defense[key]
    if defense["fuse_bn"]:
        fuse_model_bn(exported)
        if any(isinstance(layer, nn.BatchNorm2d) for layer in exported.modules()):
            raise RuntimeError("Слияние BN неполное")
    normalization = ({"location": "inside_model", "mean": [0.485, 0.456, 0.406],
                      "std": [0.229, 0.224, 0.225]} if name == "resnet18" else
                     {"location": "inside_model", "mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]})
    metadata.update({"format_version": 1, "architecture": name, "model_name": name,
                     "img_size": 64, "num_classes": 5, "pixel_range": [0.0, 1.0],
                     "normalization": normalization, "defenses": defense,
                     "finetune_bn": bool(metadata.get("finetune_bn", True)),
                     "torch_version": str(torch.__version__), "inference_mode": "eval",
                     "pretrained_weights": "IMAGENET1K_V1" if name == "resnet18" else None})
    state = {key: value.detach().cpu().clone() for key, value in exported.state_dict().items()}
    torch.save(state, path / "weights.pth")
    (path / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def save_training_plots(history, output_path):
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["loss"], label="Train loss")
    axes[0].plot(history["eval_loss"], label="Clean eval loss")
    axes[0].set_title("Функция потерь")
    axes[1].plot(history["train_acc"], label="Train accuracy")
    axes[1].plot(history["acc"], label="Clean eval accuracy")
    axes[1].axhline(1.0, color="green", linestyle="--")
    axes[1].set_title("Запоминание пяти изображений")
    for ax in axes:
        ax.set_xlabel("Эпоха")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path
