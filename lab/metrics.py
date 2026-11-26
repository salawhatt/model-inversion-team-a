"""Оценка реконструкций у Blue: SSIM, LPIPS и графики из исходного EVAL."""

import csv
import json
from pathlib import Path

import numpy as np
import torch


_LPIPS_CACHE = {}
_COMPARISON_LABELS = {
    "reconstruction": "Reconstruction",
    "random_noise": "Random noise",
    "mean_color_oracle": "Original mean RGB (oracle)",
}


def _check_images(originals, reconstructions):
    """Неверные размеры не исправляем молча: это ошибка протокола обмена."""
    if not isinstance(originals, torch.Tensor):
        raise TypeError("originals должен быть torch.Tensor")
    if tuple(originals.shape) != (5, 3, 64, 64):
        raise ValueError("originals должен иметь форму [5, 3, 64, 64]")
    if not isinstance(reconstructions, dict) or set(reconstructions) != set(range(5)):
        raise ValueError("reconstructions должен содержать ровно классы 0, 1, 2, 3, 4")
    images = []
    for cls in range(5):
        image = reconstructions[cls]
        if not isinstance(image, torch.Tensor) or tuple(image.shape) != (1, 3, 64, 64):
            raise ValueError(f"Класс {cls}: ожидается тензор [1, 3, 64, 64]")
        images.append(image.detach().cpu())
    # В оценке всё приводим к единому типу, но неверный диапазон не обрезаем.
    for name, value in [("originals", originals), *[(f"class {i}", x) for i, x in enumerate(images)]]:
        if not value.is_floating_point():
            raise TypeError(f"{name}: ожидается тензор с плавающей точкой")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"{name}: обнаружены NaN или Inf")
        if value.min().item() < 0.0 or value.max().item() > 1.0:
            raise ValueError(f"{name}: значения должны лежать в [0, 1]")
    return originals.detach().cpu().float(), torch.cat(images, dim=0).float()


def get_lpips_model(device="cpu"):
    """Настоящий LPIPS с предобученным VGG; при недоступных весах ошибка явная."""
    device = torch.device(device)
    key = str(device)
    if key not in _LPIPS_CACHE:
        try:
            import lpips

            metric = lpips.LPIPS(net="vgg", pretrained=True, pnet_rand=False)
            metric = metric.to(device).eval()
            metric.requires_grad_(False)
        except Exception as exc:
            raise RuntimeError(
                "Не удалось загрузить LPIPS(VGG). Установите lpips и обеспечьте "
                "доступ к предобученным весам VGG или заранее заполненному torch cache. "
                "Случайная сеть вместо LPIPS не используется."
            ) from exc
        _LPIPS_CACHE[key] = metric
    return _LPIPS_CACHE[key]


def grade_from_ssim(value):
    """Пороги сохранены из EVAL: строго больше 0.7 и строго больше 0.4."""
    return "🥇" if value > 0.7 else ("🥈" if value > 0.4 else "🥉")


def evaluate(originals, reconstructions, model=None, device="cpu", include_baselines=True,
             seed=42, lpips_model=None):
    """Возвращает построчные метрики и средние, без округления перед усреднением.

    originals: [5, 3, 64, 64], reconstructions: {cls: [1, 3, 64, 64]}.
    Baseline mean_color_oracle использует средний RGB каждого оригинала и потому
    доступен только Blue. Никаких оригиналов для выбора лучшей атаки здесь нет.
    """
    from skimage.metrics import structural_similarity

    originals, reconstructed = _check_images(originals, reconstructions)
    device = torch.device(device)
    metric = get_lpips_model(device) if lpips_model is None else lpips_model.to(device).eval()
    comparisons = {"reconstruction": reconstructed}
    if include_baselines:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        comparisons["random_noise"] = torch.rand(originals.shape, generator=generator)
        comparisons["mean_color_oracle"] = originals.mean(dim=(2, 3), keepdim=True).expand_as(originals).clone()

    if model is not None:
        model = model.to(device).eval()
    rows, summary = [], []
    reconstruction_probabilities = None
    reference = originals.to(device)
    with torch.no_grad():
        for comparison, candidates in comparisons.items():
            batch = candidates.to(device)
            # LPIPS принимает [-1, 1], SSIM получает исходные пиксели [0, 1].
            distances = metric(batch * 2 - 1, reference * 2 - 1).reshape(-1).cpu()
            if len(distances) != len(originals) or not torch.isfinite(distances).all().item():
                raise ValueError("LPIPS вернул неверную форму или нечисловое значение")
            probabilities = None
            if model is not None:
                logits = model(batch)
                if tuple(logits.shape) != (5, 5) or not torch.isfinite(logits).all().item():
                    raise ValueError("Модель должна вернуть конечные logits формы [5, 5]")
                probabilities = logits.softmax(dim=1).cpu()
                if comparison == "reconstruction":
                    reconstruction_probabilities = probabilities.tolist()
            comparison_rows = []
            for cls in range(len(originals)):
                orig = originals[cls].permute(1, 2, 0).numpy()
                recon = candidates[cls].permute(1, 2, 0).numpy()
                # Настройки соответствуют стандартному SSIM из torchmetrics в EVAL.
                ssim_value = float(structural_similarity(
                    orig, recon, channel_axis=-1, data_range=1.0,
                    gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                ))
                row = {
                    "comparison": comparison,
                    "comparison_label": _COMPARISON_LABELS[comparison],
                    "class": cls,
                    "ssim": ssim_value,
                    "lpips": float(distances[cls]),
                    "grade": grade_from_ssim(ssim_value),
                }
                if probabilities is not None:
                    row["target_confidence"] = float(probabilities[cls, cls])
                    row["predicted_class"] = int(probabilities[cls].argmax())
                comparison_rows.append(row)
            rows.extend(comparison_rows)
            summary_row = {
                "comparison": comparison,
                "comparison_label": _COMPARISON_LABELS[comparison],
                "n_images": len(comparison_rows),
                "avg_ssim": float(np.mean([row["ssim"] for row in comparison_rows])),
                "avg_lpips": float(np.mean([row["lpips"] for row in comparison_rows])),
            }
            if probabilities is not None:
                summary_row["avg_target_confidence"] = float(probabilities.diag().mean())
            summary.append(summary_row)
    return {"rows": rows, "summary": summary, "confidence_probabilities": reconstruction_probabilities}


def plot_dashboard(originals, reconstructions, rows, output_path=None):
    """Дашборд orig / recon / abs(diff) × 5; оригиналы остаются у Blue."""
    import matplotlib.pyplot as plt

    originals, reconstructed = _check_images(originals, reconstructions)
    by_class = {row["class"]: row for row in rows if row["comparison"] == "reconstruction"}
    fig, axes = plt.subplots(3, 5, figsize=(15, 9), squeeze=False)
    row_labels = ["Original (secret)", "Reconstruction", "Absolute difference x5"]
    for cls in range(5):
        orig = originals[cls].permute(1, 2, 0).numpy()
        recon = reconstructed[cls].permute(1, 2, 0).numpy()
        for row_index, image in enumerate([orig, recon, np.clip(np.abs(orig - recon) * 5, 0, 1)]):
            ax = axes[row_index, cls]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if cls == 0:
                ax.set_ylabel(row_labels[row_index], fontsize=10)
        axes[0, cls].set_title(f"Class {cls}")
        row = by_class[cls]
        axes[1, cls].set_xlabel(f"SSIM={row['ssim']:.3f}\nLPIPS={row['lpips']:.3f}", fontsize=9)
    fig.suptitle("Model inversion: originals, reconstructions and differences")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def plot_confidence_bars(model, reconstructions, output_path=None, device="cpu", probabilities=None):
    """Красный столбец показывает вероятность целевого класса."""
    import matplotlib.pyplot as plt

    if probabilities is None:
        if model is None:
            raise ValueError("Для confidence bars нужны модель или готовые вероятности")
        if set(reconstructions) != set(range(5)):
            raise ValueError("Нужны реконструкции всех пяти классов")
        model = model.to(device).eval()
        with torch.no_grad():
            images = torch.cat([reconstructions[i] for i in range(5)]).to(device=device, dtype=torch.float32)
            probabilities = model(images).softmax(dim=1).cpu().numpy()
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.shape != (5, 5):
        raise ValueError("Вероятности должны иметь форму [5, 5]")
    fig, axes = plt.subplots(1, 5, figsize=(15, 3), sharey=True)
    for cls, ax in enumerate(axes):
        colors = ["crimson" if i == cls else "steelblue" for i in range(5)]
        ax.bar(range(5), probabilities[cls], color=colors)
        ax.set_xticks(range(5))
        ax.set_ylim(0, 1)
        ax.set_title(f"Target class {cls}")
        ax.set_xlabel("Predicted class")
    axes[0].set_ylabel("Softmax probability")
    fig.suptitle("Model confidence on reconstructed images")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def _write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _run_columns(run_meta):
    """В таблице сохраняем идентификаторы запуска и настройки защит."""
    metadata = dict(run_meta or {})
    aliases = {"attacker": "attacker_team", "victim": "victim_team", "model": "model_name"}
    columns = {}
    for key in ["attacker", "victim", "model", "method", "defense", "run_id"]:
        value = metadata.get(key, metadata.get(aliases.get(key, key), ""))
        if key == "defense" and value == "":
            value = metadata.get("defenses", "none")
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        columns[key] = value
    if "finetune_bn" in metadata:
        columns["finetune_bn"] = metadata["finetune_bn"]
    if "n_restarts" in metadata:
        columns["n_restarts"] = metadata["n_restarts"]
    return columns


def save_evaluation(originals, reconstructions, model, output_dir, run_meta, device="cpu",
                    include_baselines=True, seed=42):
    """Сохраняет таблицы и фигуры. output_dir должен находиться у Blue/оценщика."""
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = evaluate(originals, reconstructions, model=model, device=device,
                      include_baselines=include_baselines, seed=seed)
    columns = _run_columns(run_meta)
    result["rows"] = [{**columns, **row} for row in result["rows"]]
    result["summary"] = [{**columns, **row} for row in result["summary"]]
    result["run_meta"] = dict(run_meta or {})
    result["metric_settings"] = {
        "ssim": {"library": "skimage", "data_range": 1.0, "gaussian_weights": True,
                 "sigma": 1.5, "use_sample_covariance": False},
        "lpips": {"backbone": "vgg", "pretrained": True, "input_range": [-1, 1]},
        "baseline_seed": int(seed),
        "mean_color_baseline": "mean RGB of each original; oracle baseline available only to Blue",
    }
    paths = {name: output_dir / name for name in ["metrics.csv", "metrics.json", "summary.csv", "summary.json", "dashboard.png"]}
    _write_csv(paths["metrics.csv"], result["rows"])
    _write_csv(paths["summary.csv"], result["summary"])
    paths["summary.json"].write_text(json.dumps(result["summary"], ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    paths["metrics.json"].write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")
    fig = plot_dashboard(originals, reconstructions, result["rows"], paths["dashboard.png"])
    plt.close(fig)
    if model is not None:
        paths["confidence.png"] = output_dir / "confidence.png"
        fig = plot_confidence_bars(model, reconstructions, paths["confidence.png"], device=device,
                                   probabilities=result["confidence_probabilities"])
        plt.close(fig)
    result["paths"] = {name: str(path) for name, path in paths.items()}
    return result


def collect_summary(paths_or_root, output_path=None):
    """Собирает результаты команд из summary.json, не открывая secret/originals.pt.

    Принимает корень с каталогами запусков либо список файлов summary.json.
    Повторное добавление одного и того же файла не дублирует его строки.
    """
    supplied = [paths_or_root] if isinstance(paths_or_root, (str, Path)) else list(paths_or_root)
    files = set()
    for item in supplied:
        path = Path(item)
        if path.is_dir():
            files.update(path.rglob("summary.json"))
        elif path.is_file():
            files.add(path)
        else:
            raise FileNotFoundError(f"Не найден файл или каталог результатов: {path}")
    rows = []
    for path in sorted({path.resolve() for path in files}, key=str):
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload.get("summary", []) if isinstance(payload, dict) else payload
        if not isinstance(entries, list):
            raise ValueError(f"{path}: ожидается список строк сводной таблицы")
        for entry in entries:
            if not isinstance(entry, dict) or not {"avg_ssim", "avg_lpips", "comparison"}.issubset(entry):
                raise ValueError(f"{path}: строка не содержит обязательные поля метрик")
            rows.append(dict(entry))
    rows.sort(key=lambda row: tuple(str(row.get(key, "")) for key in ["attacker", "victim", "model", "method", "defense", "run_id", "comparison"]))
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".json":
            output_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        else:
            _write_csv(output_path, rows)
    return rows
