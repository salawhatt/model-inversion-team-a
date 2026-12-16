"""Первые 1600 шагов третьего запуска на цветной SmallCNN B со слайда 8."""

import argparse
import csv
import math
from pathlib import Path

import torch
from PIL import Image

from lab.models import load_handoff
from lab.red import attack_options
from lab.shape_prior import invert_shape_batch


class _ReplayComplete(Exception):
    """Все кадры сохранены. Выход через finally снимает хуки BatchNorm."""


def save_stages(model, meta, output, checkpoints=(0, 25, 50, 250, 1600)):
    options = attack_options(meta, "bn_shape_r3")
    if options["geometry_preset"] != "centered_upright" or options["steps"] != 8000:
        raise ValueError("Для повтора нужна SmallCNN команды B с цветного набора.")
    if not checkpoints or min(checkpoints) < 0 or max(checkpoints) > options["steps"]:
        raise ValueError("Укажите номера шагов от 0 до 8000.")
    # Один конкретный старт. T_max остаётся равным 8000 даже для двух шагов проверки.
    del options["method"], options["n_restarts"]
    output.mkdir(parents=True, exist_ok=False)
    labels = {
        "background_rgb": ("bg_r", "bg_g", "bg_b"),
        "foreground_rgb": ("fg_r", "fg_g", "fg_b"),
        "center_normalized": ("x", "y"),
        "radius_normalized": ("r_x", "r_y"),
        "shape_mix_circle_rectangle_triangle": ("p_circle", "p_rectangle", "p_triangle"),
    }
    rows = []

    def observe(step, images, decoded, loss):
        if step not in checkpoints:
            return
        pixels = (255 * images).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        for i, rgb in enumerate(pixels):
            name = f"step_{step:04d}_c{i}.png"
            Image.fromarray(rgb).save(output / name)
            row = {"source": "replay", "step": step, "class": i, "filename": name, "loss": loss}
            for key, values in decoded.items():
                row.update(zip(labels.get(key, (key,)), values[i].flatten().tolist(), strict=True))
            row["rotation_degrees"] = math.degrees(row["rotation_radians"])
            rows.append(row)
        print(f"Шаг {step}, L={loss:.8f}", flush=True)
        if step == max(checkpoints):
            raise _ReplayComplete

    try:
        invert_shape_batch(model, seed=44, on_candidate=observe, **options)
    except _ReplayComplete:
        with (output / "stages.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-dir", type=Path, required=True, help="Папка B с weights.pth и meta.json")
    cli.add_argument("--output-dir", type=Path, required=True, help="Новая папка для PNG и stages.csv")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA недоступна. Используйте --device cpu.")
    torch.set_num_threads(2)
    try:
        model, meta = load_handoff(args.model_dir, device=args.device)
        save_stages(model, meta, args.output_dir)
    except (OSError, ValueError, RuntimeError) as error:
        cli.error(str(error))
