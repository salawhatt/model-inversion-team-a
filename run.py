"""ЛР 3. Обучение моделей A, восстановление по моделям B и оценка у A."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import torch

from lab.attacks import invert_with_restarts, save_reconstructions
from lab.data import FiveImageDataset, seed_everything
from lab.metrics import save_evaluation
from lab.models import build_model, load_handoff
from lab.red import attack_options, save_loss
from lab.train import save_handoff, save_training_plots, train_model


def _device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна. Используйте --device cpu.")
    return name


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def train(args):
    """Данные указывает пользователь; никаких наборов автоматически не создаём."""
    source = args.data_dir.expanduser().resolve(strict=True)
    output = args.output_dir.expanduser().resolve()
    if not source.is_dir():
        raise ValueError("--data-dir должен быть каталогом с пятью изображениями.")
    handoff = output / "handoff" / "A" / args.model
    if any((handoff / name).exists() for name in ["weights.pth", "meta.json"]):
        raise FileExistsError(f"Модель уже сохранена: {handoff}. Выберите другую --output-dir.")
    seed_everything(args.seed)
    dataset = FiveImageDataset(source, repeats=args.repeats, augment=args.augment)
    originals = dataset.get_originals().float().cpu()
    original_path = output / "secret" / "A" / "originals.pt"
    if original_path.exists():
        previous = torch.load(original_path, map_location="cpu", weights_only=True)
        if not isinstance(previous, torch.Tensor) or not torch.equal(previous, originals):
            raise ValueError("В --output-dir уже сохранён другой набор A. Выберите новую папку.")
    model = build_model(args.model, pretrained=True)
    lr = args.lr if args.lr is not None else (0.001 if args.model == "smallcnn" else 0.0003)
    history = train_model(
        model, dataset, epochs=args.epochs, max_epochs=args.max_epochs,
        min_epochs=args.min_epochs, batch_size=5, lr=lr, device=args.device,
        finetune_bn=not args.freeze_bn, label_smoothing=args.label_smoothing,
        weight_decay=args.weight_decay, seed=args.seed, balanced_batches=True,
    )
    original_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(originals, original_path)
    meta = {
        "team": "A", "model_name": args.model, "seed": args.seed,
        "clean_accuracy": history["final_accuracy"],
        "epochs_run": history["epochs_run"], "repeats": args.repeats,
        "learning_rate": lr, "class_names": dataset.class_names,
        "finetune_bn": not args.freeze_bn, "balanced_batches": True,
        "bn_calibration": "running_ema", "fuse_bn": args.fuse_bn,
        "label_smoothing": args.label_smoothing, "weight_decay": args.weight_decay,
        "augment": args.augment,
    }
    # Метки файлов могут содержать частные сведения: оставляем их только локально.
    class_names = meta.pop("class_names")
    save_handoff(model, handoff, meta)
    private = output / "secret" / "A" / "training" / args.model
    _write_json(private / "history.json", history)
    _write_json(private / "class_names.json", class_names)
    save_training_plots(history, private / "curves.png")
    print(f"Blue A / {args.model}: accuracy={history['final_accuracy']:.0%}, epochs={history['epochs_run']}")
    print(f"Handoff: {handoff}")
    print(f"Локальные оригиналы и кривые: {private.parent.parent}")


def attack(args):
    """Red использует только модель B. Пиксели оригиналов не входят в поиск."""
    handoff = args.model_dir.expanduser().resolve(strict=True)
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError("Для атаки укажите новую папку --output-dir.")
    model, meta = load_handoff(handoff, device=args.device)
    options = attack_options(meta, args.method, quick=args.quick)
    dataset = meta.get("dataset_kind", "color_shapes")
    name = meta.get("model_name", meta.get("architecture"))
    mode = "короткая проверка" if args.quick else "полный опыт"
    print(f"Red A -> B, {mode}, {dataset}, {name}, {args.method}. "
          f"Шагов: {options['steps']}. Запусков: {options['n_restarts']}.", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    batch, info = invert_with_restarts(
        model, seed=args.seed, return_info=True, verbose=True, **options,
    )
    # Выбираем всю пятёрку совместно, чтобы сохранить статистики BatchNorm.
    save_reconstructions({i: batch[i:i+1] for i in range(5)}, output / "reconstructions.pth")
    _write_json(output / "reconstructions.json", {
        "attacker": "A", "victim": "B", "model": name, "dataset_kind": dataset,
        "seed": args.seed, "device": args.device, "quick": args.quick, "preset": args.method,
        **options, "base_method": options["method"],
        "method": options["method"] if args.quick else args.method,
        "optimization": info,
    })
    save_loss(output, info, options)
    print(f"Минимум L={info['objective']:.6f}, запуск {info['best_restart']}, "
          f"шаг {info['best_step']}. Файлы в {output}")


def evaluate(args):
    """Сравнивает предоставленные файлы; новых реконструкций не создаёт."""
    reference = args.originals.expanduser().resolve(strict=True)
    incoming = args.reconstructions.expanduser().resolve(strict=True)
    if not incoming.is_file():
        raise ValueError("--reconstructions должен быть файлом тензоров .pth.")
    if reference.is_dir():
        originals = FiveImageDataset(reference, repeats=1, augment=False).get_originals()
    else:
        originals = torch.load(reference, map_location="cpu", weights_only=True)
    reconstructions = torch.load(incoming, map_location="cpu", weights_only=True)
    model = None
    metadata = {"victim": "A", "model": "not_provided", "method": "provided_file", "run_id": "evaluation"}
    if args.model_dir is not None:
        model, model_meta = load_handoff(args.model_dir.expanduser().resolve(strict=True), device=args.device)
        if model_meta.get("team") != "A":
            raise ValueError("Ожидается явно указанная модель собственной команды A.")
        metadata["model"] = model_meta["model_name"]
        metadata["defense"] = model_meta.get("defenses", {})
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Для оценки укажите новую или пустую --output-dir; результаты не перезаписываются.")
    result = save_evaluation(
        originals, reconstructions, model, output, metadata, device=args.device,
        include_baselines=not args.no_baselines, seed=args.seed,
    )
    for row in result["summary"]:
        print(f"{row['comparison']}: SSIM={row['avg_ssim']:.6f}; LPIPS={row['avg_lpips']:.6f}")
    print(f"Оценка: {output}")
    print("dashboard.png содержит ваши оригиналы: храните папку оценки локально.")


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    blue = commands.add_parser("train", help="Обучить свою модель A на пяти явно указанных изображениях")
    blue.add_argument("--data-dir", type=Path, required=True)
    blue.add_argument("--output-dir", type=Path, required=True)
    blue.add_argument("--model", choices=["smallcnn", "resnet18"], required=True)
    blue.add_argument("--epochs", type=int, default=30)
    blue.add_argument("--max-epochs", type=int, default=150)
    blue.add_argument("--min-epochs", type=int, default=6)
    blue.add_argument("--repeats", type=int, default=20)
    blue.add_argument("--lr", type=float)
    blue.add_argument("--freeze-bn", action="store_true", help="Не обновлять running statistics BN")
    blue.add_argument("--fuse-bn", action="store_true", help="Слить Conv и BN перед сохранением")
    blue.add_argument("--label-smoothing", type=float, default=0.0)
    blue.add_argument("--weight-decay", type=float, default=0.0)
    blue.add_argument("--augment", action="store_true")
    blue.set_defaults(handler=train)
    red = commands.add_parser("attack", help="Восстановить пять изображений по модели B")
    red.add_argument("--model-dir", type=Path, required=True, help="Папка B с weights.pth и meta.json")
    red.add_argument("--output-dir", type=Path, required=True, help="Новая папка для реконструкций и лоссов")
    red.add_argument("--method", choices=["bn_batch", "bn_shape", "bn_shape_r3"], default="bn_shape_r3",
                     help="Пиксели, поиск формы или три запуска поиска формы (по умолчанию)")
    red.add_argument("--quick", action="store_true", help="Проверка работы за 50 шагов и один запуск")
    red.set_defaults(handler=attack)
    assessment = commands.add_parser("eval", help="Оценить готовые реконструкции по собственным оригиналам A")
    assessment.add_argument("--originals", type=Path, required=True, help="Свой originals.pt или каталог пяти изображений")
    assessment.add_argument("--reconstructions", type=Path, required=True, help="Готовый dict {0..4: tensor[1,3,64,64]}")
    assessment.add_argument("--output-dir", type=Path, required=True, help="Приватная новая папка, включая dashboard с оригиналами")
    assessment.add_argument("--model-dir", type=Path, help="Своя handoff/A/<model>; нужна только для confidence")
    assessment.add_argument("--no-baselines", action="store_true")
    assessment.set_defaults(handler=evaluate)
    for command in [blue, red, assessment]:
        command.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--threads", type=int, default=2)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        if args.threads < 1:
            raise ValueError("--threads должен быть положительным.")
        if args.command == "train":
            if args.min_epochs < 1 or args.repeats < 1:
                raise ValueError("--min-epochs и --repeats должны быть положительными.")
            if args.lr is not None and args.lr <= 0:
                raise ValueError("--lr должен быть положительным.")
        args.device = _device(args.device)
        torch.set_num_threads(args.threads)
        args.handler(args)
    except (ValueError, TypeError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        cli.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
