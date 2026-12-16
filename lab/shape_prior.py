"""Отдельная инверсия с сильным геометрическим prior для синтетического демо.

Это не универсальная атака: предполагаются плавный цветной фон, один простой
объект и возможная светлая горизонтальная полоска. Их цвета, форма, положение
и размеры неизвестны и оптимизируются. Оригиналы и генератор данных не нужны.
Отдельный grayscale_upright prior предполагает серые фигуры без градиентов,
полосок и поворота; его результаты относятся только к отдельному контролю.
"""

import math
from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F

from .attacks import _prepare_model, total_variation


def _render_shapes(parameters, grid_x, grid_y, geometry_preset="generic"):
    """Дифференцируемый рендер из общих для всех классов типов параметров."""
    p = parameters
    grayscale = geometry_preset in {"grayscale_upright", "grayscale_bright", "grayscale_shared", "grayscale_aligned"}
    if grayscale:
        # Два неизвестных оттенка обучаются независимо; чисел из исходных
        # изображений здесь нет. Один канал расширяется в одинаковые RGB.
        background_rgb = p["background_gray"].sigmoid().expand(-1, 3, -1, -1)
        foreground_rgb = p["foreground_gray"].sigmoid().expand(-1, 3, -1, -1)
        strength = torch.zeros_like(p["background_gray"])
        direction = torch.zeros_like(strength)
        background = background_rgb
    else:
        background_rgb = p["background_rgb"].sigmoid()
        foreground_rgb = p["foreground_rgb"].sigmoid()
        strength = p["gradient_strength"].sigmoid()
        direction = p["gradient_angle"]
        cos_g, sin_g = direction.cos(), direction.sin()
        # Проекция лежит в [-1,1], фон остаётся в диапазоне пикселей [0,1].
        projection = (cos_g * grid_x + sin_g * grid_y) / (cos_g.abs() + sin_g.abs() + 1e-6)
        background = background_rgb * (1.0 - strength / 2.0 + strength * projection / 2.0)

    if geometry_preset == "centered_upright":
        # Дополнительное предположение о семействе изображений: объект ближе
        # к центру и почти вертикален. Ни один параметр не задан по классу.
        center = 0.35 * p["center"].tanh()
        radius = 0.15 + 0.65 * p["radius"].sigmoid()
        rotation = 0.35 * p["rotation"].tanh()
    else:
        center = p["center"].sigmoid() * 2.0 - 1.0
        radius = 0.08 + 0.87 * p["radius"].sigmoid()
        rotation = torch.zeros_like(center[:, :1]) if grayscale else p["rotation"]
    dx, dy = grid_x - center[:, :1], grid_y - center[:, 1:]
    cos_r, sin_r = rotation.cos(), rotation.sin()
    local_x = (cos_r * dx + sin_r * dy) / radius[:, :1]
    local_y = (-sin_r * dx + cos_r * dy) / radius[:, 1:]

    # Окружность, прямоугольник и треугольник заданы мягкими масками.
    # Для круга радиус одинаков по обеим осям; остальные формы допускают аспект.
    circle_radius = radius.mean(dim=1, keepdim=True)
    circle_distance = 1.0 - torch.sqrt(dx.square() + dy.square() + 1e-8) / circle_radius
    rectangle_distance = 1.0 - torch.maximum(local_x.abs(), local_y.abs())
    triangle_distance = torch.minimum(
        1.0 - local_y,
        torch.minimum(local_y + 1.0 + 2.0 * local_x,
                      local_y + 1.0 - 2.0 * local_x) / math.sqrt(5.0),
    )
    masks = torch.cat([circle_distance, rectangle_distance, triangle_distance], dim=1)
    masks = (40.0 * masks).sigmoid()
    shape_mix = p["shape_logits"].softmax(dim=1)
    alpha = (shape_mix * masks).sum(dim=1, keepdim=True)
    image = background * (1.0 - alpha) + foreground_rgb * alpha

    if grayscale:
        stripe_position = torch.zeros_like(strength)
        stripe_half_width = torch.zeros_like(strength)
        stripe_opacity = torch.zeros_like(strength)
        stripe_brightness = torch.zeros_like(strength)
    else:
        stripe_position = p["stripe_position"].sigmoid() * 2.0 - 1.0
        stripe_half_width = 0.003 + 0.117 * p["stripe_width"].sigmoid()
        stripe_opacity = p["stripe_opacity"].sigmoid()
        stripe_brightness = 0.5 + 0.5 * p["stripe_brightness"].sigmoid()
        stripe_mask = ((stripe_half_width - (grid_y - stripe_position).abs()) * 150.0).sigmoid()
        stripe_alpha = stripe_mask * stripe_opacity
        image = image * (1.0 - stripe_alpha) + stripe_brightness * stripe_alpha

    decoded = {
        "background_rgb": background_rgb,
        "foreground_rgb": foreground_rgb,
        "gradient_strength": strength,
        "gradient_angle_radians": direction,
        "center_normalized": center,
        "radius_normalized": radius,
        "rotation_radians": rotation,
        "shape_mix_circle_rectangle_triangle": shape_mix,
        "stripe_position_normalized": stripe_position,
        "stripe_half_width_normalized": stripe_half_width,
        "stripe_opacity": stripe_opacity,
        "stripe_brightness": stripe_brightness,
    }
    return image.clamp(0, 1), decoded


def invert_shape_batch(model, *, num_classes=5, img_size=64, steps=3000,
                       lr=0.03, lambda_bn=10.0, lambda_tv=0.1, lambda_l2=0.0,
                       first_bn_multiplier=10.0, jitter=0, pyramid=None,
                       seed=42, verbose=False, return_info=False,
                       geometry_preset="generic", optimize_assignment=False, on_candidate=None):
    """Оптимизирует пять изображений по model-only objective CE + BN + TV + L2.

    Все классы имеют одну и ту же случайную инициализацию по распределению.
    Только CE связывает номер изображения с целевым классом. Параметры не
    задают известные цвета/контуры исходного набора и не читают secret/.

    centered_upright — ещё более сильное дополнительное предположение:
    центр объекта лежит в центральной области, поворот ограничен примерно
    ±20 градусами. Оно не подходит для произвольных изображений и всегда
    записывается в metadata отдельно от исходного generic prior.

    grayscale_upright — отдельный контрольный prior: однотонные неизвестные
    серые фон/объект, без полоски, градиента и поворота. Центры, размеры и смесь
    всех трёх форм обучаются независимо для каждого класса без заданной связи
    класса с формой. Точные оттенки и геометрия контролю не передаются.
    grayscale_bright отличается только начальным приближением светлого
    объекта на тёмном фоне. Значения оттенков затем свободно обучаются.
    grayscale_shared дополнительно связывает неизвестные оттенки фона
    и объекта между всеми пятью изображениями. Геометрия остаётся отдельной.
    grayscale_aligned также предполагает общий неизвестный центр фигур.
    """
    if num_classes != 5 or img_size != 64:
        raise ValueError("Для этой лабораторной нужны num_classes=5 и img_size=64")
    if pyramid is not None:
        raise ValueError("Геометрический prior не использует pyramid; задайте pyramid=None")
    if geometry_preset not in {"generic", "centered_upright", "grayscale_upright", "grayscale_bright", "grayscale_shared", "grayscale_aligned"}:
        raise ValueError("Неизвестный geometry_preset")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps должен быть положительным целым числом")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr должен быть конечным и > 0")
    if not isinstance(jitter, int) or isinstance(jitter, bool) or jitter < 0:
        raise ValueError("jitter должен быть целым числом >= 0")
    if any(not math.isfinite(v) or v < 0 for v in (lambda_bn, lambda_tv, lambda_l2)):
        raise ValueError("Коэффициенты loss должны быть конечными и >= 0")
    if not math.isfinite(first_bn_multiplier) or first_bn_multiplier <= 0:
        raise ValueError("first_bn_multiplier должен быть конечным и > 0")

    device = _prepare_model(model)
    bn_layers = {name: layer for name, layer in model.named_modules()
                 if isinstance(layer, nn.BatchNorm2d)}
    if not bn_layers:
        raise ValueError("bn_shape требует BatchNorm2d с сохранёнными статистиками")
    for name, layer in bn_layers.items():
        if layer.running_mean is None or layer.running_var is None:
            raise ValueError(f"У BN-слоя {name} нет running statistics")
    targets = torch.arange(num_classes, device=device)
    # BN, TV и L2 не зависят от перестановки изображений в батче. Можно
    # выбрать соответствие изображения классу по минимальной CE самой модели.
    # Перебор 5! порядков не использует оригиналы или метрики Blue.
    orders = torch.tensor(list(permutations(range(num_classes))), device=device) if optimize_assignment else None
    generator = torch.Generator(device=device).manual_seed(int(seed))
    shift_generator = torch.Generator().manual_seed(int(seed) + 1000003)

    def random_parameter(channels, scale=1.0, offset=0.0):
        value = torch.randn((num_classes, channels, 1, 1), device=device,
                            dtype=torch.float32, generator=generator)
        return nn.Parameter(value * scale + offset)

    # Ни одна инициализация не зависит от номера класса или команды.
    centered = geometry_preset == "centered_upright"
    grayscale = geometry_preset in {"grayscale_upright", "grayscale_bright", "grayscale_shared", "grayscale_aligned"}
    # В дополнительном preset начальный физический радиус близок к 0.5.
    radius_offset = math.log((0.5 - 0.15) / (0.8 - 0.5)) if centered else 0.0
    if grayscale:
        # Не создаём неиспользуемые параметры градиента/полоски/поворота:
        # каждый оптимизируемый параметр должен участвовать в рендере.
        parameters = {
            # Дополнительный вариант начинает со светлой фигуры на тёмном
            # фоне. Оттенки неизвестны и затем свободно оптимизируются.
            "background_gray": random_parameter(1, 0.1, -1.0 if geometry_preset != "grayscale_upright" else 0.0),
            "foreground_gray": random_parameter(1, 0.1, 1.0 if geometry_preset != "grayscale_upright" else 0.0),
            "center": random_parameter(2, 0.1),
            "radius": random_parameter(2, 0.1),
            "shape_logits": random_parameter(3, 0.2),
        }
    else:
        parameters = {
            "background_rgb": random_parameter(3, 0.1 if centered else 1.0),
            "foreground_rgb": random_parameter(3, 0.1 if centered else 1.0),
            "gradient_strength": random_parameter(1, 0.5),
            "gradient_angle": random_parameter(1, math.pi),
            "center": random_parameter(2, 0.1 if centered else 0.7),
            "radius": random_parameter(2, 0.1 if centered else 0.5, radius_offset),
            "rotation": random_parameter(1, 0.1 if centered else math.pi),
            "shape_logits": random_parameter(3, 0.2),
            "stripe_position": random_parameter(1, 1.2),
            "stripe_width": random_parameter(1, 0.5, -1.5),
            "stripe_opacity": random_parameter(1, 0.5, -2.0),
            "stripe_brightness": random_parameter(1, 0.5, 1.0),
        }
    if geometry_preset in {"grayscale_shared", "grayscale_aligned"}:
        # Сильное отдельное предположение: у пяти фигур общий неизвестный
        # оттенок фона и общий неизвестный оттенок объекта.
        for key in ["background_gray", "foreground_gray"]:
            parameters[key] = nn.Parameter(parameters[key][:1].detach().clone())
    if geometry_preset == "grayscale_aligned":
        # Ещё одно явно ограниченное условие контроля: центры объектов
        # выровнены. Общая координата неизвестна и также обучается.
        parameters["center"] = nn.Parameter(parameters["center"][:1].detach().clone())
    coordinates = torch.linspace(-1, 1, img_size, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    grid_x, grid_y = grid_x[None, None], grid_y[None, None]
    optimizer = torch.optim.Adam(list(parameters.values()), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    captured, hooks = {}, []

    def make_hook(name):
        def hook(module, inputs, output):
            captured[name] = inputs[0]
        return hook

    def objective(image, use_jitter=False):
        captured.clear()
        model_input = image
        if use_jitter and jitter:
            shifts = torch.randint(-jitter, jitter + 1, (2,), generator=shift_generator).tolist()
            model_input = torch.roll(image, shifts=shifts, dims=(2, 3))
        logits = model(model_input)
        if logits.shape != (num_classes, num_classes):
            raise ValueError("Выход модели должен иметь форму [5,5]")
        order = targets
        if orders is not None:
            costs = -logits.detach().log_softmax(1)
            order = orders[costs[orders, targets].sum(1).argmin()]
            logits = logits[order]
        ce = F.cross_entropy(logits, targets)
        assert captured, "BN-хуки не захватили активации"
        missing = set(bn_layers) - set(captured)
        if missing:
            raise RuntimeError(f"BN-хуки не сработали: {sorted(missing)}")
        bn = image.new_zeros(())
        for index, (name, layer) in enumerate(bn_layers.items()):
            features = captured[name]
            mean = features.mean(dim=(0, 2, 3))
            variance = features.var(dim=(0, 2, 3), unbiased=False)
            weight = first_bn_multiplier if index == 0 else 1.0
            bn = bn + weight * (F.mse_loss(mean, layer.running_mean)
                                + F.mse_loss(variance, layer.running_var))
        tv = total_variation(image)
        l2 = image.flatten(1).norm(p=2, dim=1).mean()
        loss = ce + lambda_bn * bn + lambda_tv * tv + lambda_l2 * l2
        return loss, logits, {"ce": ce, "bn": bn, "tv": tv, "l2": l2}, order

    trace, best_loss, best_image, best_parameters = [], float("inf"), None, None
    best_step = 0

    def evaluate_candidate(step):
        nonlocal best_loss, best_image, best_parameters, best_step
        with torch.no_grad():
            image, decoded = _render_shapes(parameters, grid_x, grid_y, geometry_preset)
            loss, logits, parts, order = objective(image)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Неконечный objective геометрической инверсии, шаг {step}")
            row = {"step": step, "resolution": img_size, "objective": float(loss),
                   **{key: float(value) for key, value in parts.items()},
                   "confidences": logits.softmax(1).diag().tolist()}
            trace.append(row)
            if row["objective"] < best_loss:
                best_loss, best_step = row["objective"], step
                best_image = image[order].detach().clone()
                best_parameters = {key: value.expand(num_classes, -1, -1, -1)[order].detach().clone()
                                   for key, value in parameters.items()}
            if on_candidate is not None:
                # Наблюдатель получает текущую пятёрку в порядке рендера, до перестановки.
                on_candidate(step, image, decoded, row["objective"])
            return row

    try:
        for name, layer in bn_layers.items():
            hooks.append(layer.register_forward_hook(make_hook(name)))
        evaluate_candidate(0)
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            image, _ = _render_shapes(parameters, grid_x, grid_y, geometry_preset)
            loss, _, _, _ = objective(image, use_jitter=True)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Неконечный loss геометрической инверсии, шаг {step}")
            loss.backward()
            if any(value.grad is None or not torch.isfinite(value.grad).all()
                   for value in parameters.values()):
                raise FloatingPointError("Градиенты параметров геометрического prior отсутствуют или неконечны")
            optimizer.step()
            scheduler.step()
            row = evaluate_candidate(step)
            if verbose and (step == 1 or step == steps or step % max(1, steps // 5) == 0):
                print(f"  bn_shape {step}/{steps}: loss={row['objective']:.5f}, "
                      f"conf={sum(row['confidences']) / num_classes:.4f}", flush=True)
        assert best_image is not None and best_parameters is not None
        with torch.no_grad():
            loss, logits, parts, _ = objective(best_image)
            _, decoded = _render_shapes(best_parameters, grid_x, grid_y, geometry_preset)
        info = {
            "method": "bn_shape", "seed": int(seed), "steps": steps,
            "objective": float(loss), "best_step": best_step,
            "confidences": logits.softmax(1).diag().tolist(),
            "loss_components": {key: float(value) for key, value in parts.items()},
            "bn_layers": list(bn_layers), "trace": trace,
            "pyramid": None, "first_bn_multiplier": float(first_bn_multiplier),
            "geometry_preset": geometry_preset,
            "optimize_assignment": bool(optimize_assignment),
            "brightness_initialization": "light foreground, dark background; learned values" if geometry_preset in {"grayscale_bright", "grayscale_shared", "grayscale_aligned"} else "neutral",
            "shared_unknown_gray_levels": geometry_preset in {"grayscale_shared", "grayscale_aligned"},
            "shared_unknown_center": geometry_preset == "grayscale_aligned",
            "domain_prior": ("unknown constant grayscale background and foreground; one upright mixed circle/rectangle/triangle; no gradient or stripe"
                             if grayscale else "smooth linear background, one mixed circle/rectangle/triangle, optional light horizontal stripe"),
            "geometry_assumption": ("identical RGB channels; rotation fixed to zero; shared learned center and gray levels; independent radii; no class-to-shape mapping"
                                    if geometry_preset == "grayscale_aligned" else "identical RGB channels; rotation fixed to zero; centers and radii learned independently; no class-to-shape mapping"
                                    if grayscale else ("center within [-0.35,0.35], rotation within +/-0.35 radians, radii within [0.15,0.8]"
                                                       if centered else "generic centers, sizes and rotations")),
            "shape_parameters": {key: value.detach().cpu().flatten(1).tolist()
                                 for key, value in decoded.items()},
            "raw_parameters": {key: value.detach().cpu().flatten(1).tolist()
                               for key, value in best_parameters.items()},
        }
        result = best_image.detach().clamp(0, 1).float()
        return (result, info) if return_info else result
    finally:
        for hook in hooks:
            hook.remove()
        captured.clear()
