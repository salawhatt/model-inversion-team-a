"""Градиентная инверсия в пространстве пикселей [0, 1].

Модуль Red использует только переданную модель: исходные изображения ему не нужны.
"""

from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as F


def total_variation(x):
    """Штраф за резкие перепады между соседними пикселями."""
    return ((x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
            + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean())


def _prepare_model(model):
    model.eval()
    model.float()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    first = next(model.parameters(), None)
    if first is None:
        first = next(model.buffers(), None)
    return first.device if first is not None else torch.device("cpu")


def _shape(image_shape, img_size, batch_size):
    shape = tuple(image_shape) if image_shape is not None else (
        batch_size, 3, img_size, img_size)
    if len(shape) != 4 or shape[:2] != (batch_size, 3):
        raise ValueError(f"Ожидается форма [{batch_size}, 3, H, W], получено {shape}")
    if shape[2] < 2 or shape[3] < 2:
        raise ValueError("Размер изображения должен быть не меньше 2 × 2")
    return shape


def _invert(model, targets, *, method, image_shape=None, img_size=64,
            steps=3000, lr=0.02, lambda_bn=10.0, lambda_tv=5e-3,
            lambda_l2=1e-3, jitter=2, seed=42, verbose=False,
            return_info=False, pyramid=None, first_bn_multiplier=1.0):
    if steps < 1 or lr <= 0 or jitter < 0:
        raise ValueError("Требуются steps >= 1, lr > 0 и jitter >= 0")
    if any(not math.isfinite(v) or v < 0
           for v in (lambda_bn, lambda_tv, lambda_l2)):
        raise ValueError("Коэффициенты регуляризации должны быть конечными и >= 0")
    if not math.isfinite(first_bn_multiplier) or first_bn_multiplier <= 0:
        raise ValueError("first_bn_multiplier должен быть конечным и > 0")
    device = _prepare_model(model)
    targets = torch.as_tensor(targets, dtype=torch.long, device=device)
    if targets.ndim != 1 or not targets.numel() or (targets < 0).any():
        raise ValueError("Нужен непустой список неотрицательных целевых классов")
    shape = _shape(image_shape, img_size, len(targets))
    if pyramid is not None:
        if not isinstance(pyramid, (list, tuple)) or not pyramid:
            raise ValueError("pyramid должен быть непустым списком разрешений, например [16, 32, 64]")
        if any(isinstance(size, bool) or not isinstance(size, int)
               or size < 1 or size > img_size for size in pyramid):
            raise ValueError("Разрешения pyramid должны быть целыми числами от 1 до img_size")
        if any(left >= right for left, right in zip(pyramid, pyramid[1:])):
            raise ValueError("Разрешения pyramid должны строго возрастать")
        if pyramid[-1] != img_size or shape[2:] != (img_size, img_size):
            raise ValueError("Последнее разрешение pyramid и размер квадратного выхода должны равняться img_size")
        if steps < len(pyramid):
            raise ValueError("Нужен хотя бы один шаг оптимизации на каждое разрешение pyramid")
        resolutions = list(pyramid)
    else:
        resolutions = [shape[-1]]
    # Число steps означает общий бюджет, а не бюджет каждой ступени.
    stage_steps, remainder = divmod(steps, len(resolutions))
    budgets = [stage_steps + int(i < remainder) for i in range(len(resolutions))]
    generator = torch.Generator(device=device).manual_seed(int(seed))
    shift_generator = torch.Generator().manual_seed(int(seed) + 1000003)
    latent_shape = shape if pyramid is None else (*shape[:2], resolutions[0], resolutions[0])
    x = torch.rand(latent_shape, device=device, dtype=torch.float32,
                   generator=generator, requires_grad=True)
    optimizer = torch.optim.Adam([x], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=budgets[0])

    def render():
        # Модель, BN и все штрафы всегда видят итоговое разрешение 64×64.
        # При pyramid=None возвращаем сам x, сохраняя исходную оптимизацию.
        if x.shape[2:] == shape[2:]:
            return x
        return F.interpolate(x, size=shape[2:], mode="bilinear", align_corners=False).clamp(0, 1)

    # named_modules включает также BN в downsample-ветвях ResNet.
    bn_layers = {name: layer for name, layer in model.named_modules()
                 if isinstance(layer, nn.BatchNorm2d)} if method != "basic" else {}
    if method != "basic" and not bn_layers:
        raise ValueError("BN matching недоступен: в модели нет BatchNorm2d "
                         "(возможно, включена защита fuse_bn). Используйте basic.")
    if method != "basic":
        assert bn_layers, "Не найдены слои BatchNorm2d"
    for name, layer in bn_layers.items():
        if layer.running_mean is None or layer.running_var is None:
            raise ValueError(f"У слоя {name} нет сохранённых BN-статистик")

    captured, hooks = {}, []

    def make_hook(name):
        def hook(module, inputs, output):
            captured[name] = inputs[0]
        return hook

    def objective(image, use_jitter=False):
        captured.clear()
        model_input = image
        if use_jitter and jitter:
            offsets = torch.randint(-jitter, jitter + 1, (2,),
                                    generator=shift_generator).tolist()
            model_input = torch.roll(image, shifts=offsets, dims=(2, 3))
        logits = model(model_input)
        if (logits.ndim != 2 or logits.shape[0] != len(targets)
                or targets.max().item() >= logits.shape[1]):
            raise ValueError("Выход модели не соответствует целевым классам")
        ce = F.cross_entropy(logits, targets)
        bn_loss = image.new_zeros(())
        if bn_layers:
            assert captured, "BN-хуки не захватили активации"
            missing = set(bn_layers) - set(captured)
            if missing:
                raise RuntimeError(f"BN-хуки не сработали: {sorted(missing)}")
            for layer_index, (name, layer) in enumerate(bn_layers.items()):
                features = captured[name]
                mean = features.mean(dim=(0, 2, 3))
                # Статистики всего батча, как в DeepInversion. Для bn_batch
                # батч содержит по одному оптимизируемому изображению на класс.
                variance = features.var(dim=(0, 2, 3), unbiased=False)
                mean_loss = F.mse_loss(mean, layer.running_mean)
                variance_loss = F.mse_loss(variance, layer.running_var)
                if layer_index == 0 and first_bn_multiplier != 1.0:
                    mean_loss = mean_loss * first_bn_multiplier
                    variance_loss = variance_loss * first_bn_multiplier
                bn_loss = bn_loss + mean_loss
                bn_loss = bn_loss + variance_loss
        tv = total_variation(image)
        # Средняя L2-норма изображения: тот же масштаб для batch=1 и batch=5.
        l2 = image.flatten(1).norm(p=2, dim=1).mean()
        loss = ce + lambda_bn * bn_loss + lambda_tv * tv + lambda_l2 * l2
        return loss, logits, {"ce": ce, "bn": bn_loss, "tv": tv, "l2": l2}

    trace, best_loss, best_x, best_step = [], float("inf"), None, 0
    best_resolution = resolutions[0]

    def evaluate_candidate(step):
        nonlocal best_loss, best_x, best_step, best_resolution
        # Оценка без jitter относится именно к сохраняемому x после clamp,
        # а не к изображению до optimizer.step, как было в исходном ноутбуке.
        with torch.no_grad():
            image = render()
            value, logits, parts = objective(image, use_jitter=False)
            if not torch.isfinite(value):
                raise FloatingPointError(f"Неконечный loss инверсии на шаге {step}")
            loss = float(value.item())
            conf = logits.softmax(1).gather(1, targets[:, None]).flatten().tolist()
            row = {"step": step, "resolution": x.shape[-1], "objective": loss,
                   **{name: float(v.item()) for name, v in parts.items()},
                   "confidences": conf}
            trace.append(row)
            if loss < best_loss:
                best_loss, best_x, best_step = loss, image.detach().clone(), step
                best_resolution = x.shape[-1]
            return row

    try:
        for name, layer in bn_layers.items():
            hooks.append(layer.register_forward_hook(make_hook(name)))
        evaluate_candidate(0)
        step = 0
        for stage_index, (resolution, budget) in enumerate(zip(resolutions, budgets)):
            if stage_index:
                # Переносим текущий латент на более мелкую сетку. Состояние Adam
                # имеет другую форму, поэтому на новой ступени создаём его заново.
                x = F.interpolate(x.detach(), size=(resolution, resolution),
                                  mode="bilinear", align_corners=False).clamp(0, 1).requires_grad_(True)
                optimizer = torch.optim.Adam([x], lr=lr)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=budget)
            for _ in range(budget):
                step += 1
                optimizer.zero_grad(set_to_none=True)
                loss, _, _ = objective(render(), use_jitter=True)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Неконечный loss инверсии на шаге {step}")
                loss.backward()
                if x.grad is None or not torch.isfinite(x.grad).all():
                    raise FloatingPointError("Градиент изображения отсутствует или неконечен")
                optimizer.step()
                scheduler.step()
                with torch.no_grad():
                    x.clamp_(0, 1)
                row = evaluate_candidate(step)
                if verbose and (step == 1 or step == steps or step % max(1, steps // 5) == 0):
                    print(f"  шаг {step:4d}/{steps}: loss={row['objective']:.5f}, "
                          f"conf={sum(row['confidences']) / len(targets):.4f}", flush=True)
        assert best_x is not None
        with torch.no_grad():
            # Повторный расчёт подтверждает objective возвращаемого изображения.
            best_value, best_logits, best_parts = objective(best_x)
        info = {
            "method": method, "seed": int(seed), "steps": int(steps),
            "best_step": best_step, "objective": float(best_value.item()),
            "pyramid": list(pyramid) if pyramid is not None else None,
            "first_bn_multiplier": float(first_bn_multiplier),
            "best_resolution": best_resolution,
            "loss_components": {k: float(v.item()) for k, v in best_parts.items()},
            "confidences": best_logits.softmax(1).gather(
                1, targets[:, None]).flatten().tolist(),
            "bn_layers": list(bn_layers), "trace": trace,
        }
        result = best_x.detach().clamp(0, 1).float()
        return (result, info) if return_info else result
    finally:
        for hook in hooks:
            hook.remove()
        captured.clear()


def invert_basic(model, target_class, **kwargs):
    """Базовая градиентная инверсия одного класса; результат [1, 3, H, W]."""
    return _invert(model, [target_class], method="basic", **kwargs)


def invert_bn(model, target_class, **kwargs):
    """BN matching с batch=1, оставленный для сравнения с совместной атакой."""
    return _invert(model, [target_class], method="bn", **kwargs)


def invert_bn_batch(model, num_classes=5, **kwargs):
    """Совместная инверсия классов 0..N-1; результат [N, 3, H, W]."""
    if num_classes < 1:
        raise ValueError("num_classes должно быть положительным")
    return _invert(model, list(range(num_classes)), method="bn_batch", **kwargs)


def invert_with_restarts(model, target_class=None, *, method="bn", n_restarts=2,
                         num_classes=5, seed=42, verbose=False,
                         return_info=False, **kwargs):
    """Выбирает перезапуск по полному loss, а не по насыщенной softmax-уверенности.

    Для bn_batch выбирается целый батч. Смешивание изображений из разных
    перезапусков изменило бы статистики и нарушило критерий выбора.
    """
    functions = {"basic": invert_basic, "bn": invert_bn, "bn_batch": invert_bn_batch}
    if method == "bn_shape":
        from .shape_prior import invert_shape_batch
        functions["bn_shape"] = invert_shape_batch
    if method not in functions or n_restarts < 1:
        raise ValueError("Нужны method=basic/bn/bn_batch/bn_shape и n_restarts >= 1")
    if method not in {"bn_batch", "bn_shape"} and target_class is None:
        raise ValueError("Для basic и bn требуется target_class")
    best_x, best_info, best_loss, restart_results = None, None, float("inf"), []
    for restart in range(n_restarts):
        options = dict(kwargs, seed=int(seed) + restart, verbose=verbose, return_info=True)
        if method in {"bn_batch", "bn_shape"}:
            image, info = functions[method](model, num_classes=num_classes, **options)
        else:
            image, info = functions[method](model, target_class, **options)
        restart_results.append({"restart": restart + 1, "seed": info["seed"],
                                "objective": info["objective"],
                                "confidences": info["confidences"]})
        if info["objective"] < best_loss:
            best_loss, best_x, best_info = info["objective"], image.clone(), dict(info)
            best_info["best_restart"] = restart + 1
        if verbose:
            print(f"  рестарт {restart + 1}/{n_restarts}: "
                  f"loss={info['objective']:.5f}, лучший={best_loss:.5f}", flush=True)
    best_info["n_restarts"] = n_restarts
    best_info["restarts"] = restart_results
    return (best_x, best_info) if return_info else best_x


def membership_probe(model, image, target_class, epsilon=0.02, n_samples=100,
                     seed=42, batch_size=16):
    """Эвристика чувствительности к шуму, НЕ доказательство membership.

    Сохраняем исходный score confidence × среднее падение confidence.
    Без контрольных member/non-member данных он не является вероятностью
    принадлежности обучающей выборке и может быть отрицательным.
    """
    if n_samples < 1 or batch_size < 1 or epsilon < 0:
        raise ValueError("Нужны n_samples >= 1, batch_size >= 1, epsilon >= 0")
    device = _prepare_model(model)
    image = torch.as_tensor(image).detach().to(device=device, dtype=torch.float32)
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[:2] != (1, 3):
        raise ValueError("membership_probe ожидает [3,H,W] или [1,3,H,W]")
    if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Изображение должно содержать конечные значения в [0,1]")
    generator = torch.Generator(device=device).manual_seed(int(seed))
    drops = []
    with torch.no_grad():
        logits = model(image)
        if not 0 <= target_class < logits.shape[1]:
            raise ValueError("target_class вне диапазона выходов модели")
        base_conf = logits.softmax(1)[0, target_class].item()
        for start in range(0, n_samples, batch_size):
            count = min(batch_size, n_samples - start)
            noise = torch.randn((count, *image.shape[1:]), device=device,
                                dtype=torch.float32, generator=generator) * epsilon
            perturbed = (image + noise).clamp(0, 1)
            confidences = model(perturbed).softmax(1)[:, target_class]
            drops.extend((base_conf - confidences).cpu().tolist())
    avg_drop = sum(drops) / len(drops)
    return {"base_confidence": float(base_conf),
            "avg_perturbation_drop": float(avg_drop),
            "membership_score": float(base_conf * avg_drop),
            "n_samples": n_samples, "epsilon": epsilon,
            "interpretation": "Эвристика чувствительности, не доказательство membership"}


def save_reconstructions(reconstructions, path):
    """Сохраняет стандартный CPU state и PNG-сетку рядом с ним."""
    from torchvision.utils import save_image

    path = Path(path)
    if not isinstance(reconstructions, dict) or set(reconstructions) != set(range(5)):
        raise ValueError("Ожидается dict с классами 0, 1, 2, 3, 4")
    clean = {}
    for cls in range(5):
        value = reconstructions[cls]
        if not isinstance(value, torch.Tensor) or value.shape != (1, 3, 64, 64):
            raise ValueError(f"Класс {cls}: ожидается tensor[1,3,64,64]")
        if not torch.isfinite(value).all():
            raise ValueError(f"Класс {cls}: найдены NaN/Inf")
        clean[cls] = value.detach().to(device="cpu", dtype=torch.float32).clamp(0, 1).contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(clean, path)
    save_image(torch.cat([clean[i] for i in range(5)]), path.with_suffix(".png"),
               nrow=5, padding=2)
    return path
