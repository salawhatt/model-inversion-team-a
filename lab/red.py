"""Параметры семи опытов A → B и экспорт кривых для выбранного запуска."""

import csv

from .models import canonical_model_name


def attack_options(meta, method, *, quick=False):
    """Воспроизводит настройки из таблицы опытов без доступа к метрикам качества."""
    if meta.get("team") != "B":
        raise ValueError("Для атаки A -> B нужен пакет модели команды B.")
    model = canonical_model_name(meta.get("model_name", meta.get("architecture")))
    # В ранних пакетах цветных моделей нет ключа dataset_kind.
    dataset = meta.get("dataset_kind", "color_shapes")
    if dataset not in {"color_shapes", "geometry_control"}:
        raise ValueError(f"Нет настроек для набора {dataset}.")
    small = model == "smallcnn"
    options = dict(steps=3000, n_restarts=1, lr=0.03, jitter=0, lambda_l2=0.0,
                   first_bn_multiplier=1.0, pyramid=None)
    if dataset == "geometry_control":
        if method != "bn_shape_r3":
            raise ValueError("Для отдельного серого контроля используйте --method bn_shape_r3.")
        options.update(method="bn_shape", n_restarts=3, geometry_preset="grayscale_shared",
                       lambda_bn=10.0 if small else 1.0, lambda_tv=0.01,
                       optimize_assignment=True)
    elif method == "bn_batch":
        options.update(method="bn_batch", pyramid=[16, 32, 64], lambda_bn=10.0, lambda_tv=1.0)
    elif method == "bn_shape":
        options.update(method="bn_shape", geometry_preset="centered_upright",
                       lambda_bn=10.0 if small else 1.0, lambda_tv=0.1,
                       first_bn_multiplier=10.0 if small else 1.0, optimize_assignment=False)
    elif method == "bn_shape_r3" and small:
        # Цветной опыт со слайда 8. Классы 0–4 идут в исходном порядке.
        options.update(method="bn_shape", steps=8000, n_restarts=3,
                       geometry_preset="centered_upright", lambda_bn=100.0,
                       lambda_tv=0.01, optimize_assignment=False)
    else:
        raise ValueError(f"Нет опыта {method} для {model} на {dataset}. "
                         "У цветной ResNet-18 доступны bn_batch и bn_shape.")
    if quick:
        options.update(steps=50, n_restarts=1)
    return options


def save_loss(output, info, options):
    """CSV содержит исходные величины, на графике показаны вклады с весами."""
    from matplotlib import pyplot as plt

    trace = info["trace"]
    keys = ("step", "objective", "ce", "bn", "tv", "l2")
    with (output / "loss.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trace)
    steps = [r["step"] for r in trace]
    fig, (total, parts) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    total.plot(steps, [r["objective"] for r in trace], color="#112d41")
    total.scatter(info["best_step"], info["objective"], color="#bc4219", zorder=3,
                  label=f"Минимум на шаге {info['best_step']}")
    total.set_title(f"Общий лосс, запуск № {info['best_restart']}")
    for key, weight in [("ce", 1.0), ("bn", options["lambda_bn"]), ("tv", options["lambda_tv"])]:
        parts.plot(steps, [weight * r[key] for r in trace],
                   label="CE" if key == "ce" else f"{weight:g} × {key.upper()}")
    parts.set_title("Вклад слагаемых")
    for ax in (total, parts):
        ax.set_yscale("log")
        ax.set_xlabel("Шаг оптимизации")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig.savefig(output / "loss.png", dpi=150)
    plt.close(fig)
