"""Загрузка пяти явно предоставленных изображений; генераторов данных нет."""


from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .config import IMG_SIZE, NUM_CLASSES, SEED


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class FiveImageDataset(Dataset):
    def __init__(self, root, img_size=IMG_SIZE, repeats=20, augment=False):
        self.root = Path(root)
        self.img_size = int(img_size)
        self.repeats = int(repeats)
        self.augment = bool(augment)
        if self.repeats < 1 or self.img_size < 1:
            raise ValueError("repeats и img_size должны быть положительными")
        self.files = sorted(
            p for p in self.root.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if len(self.files) != NUM_CLASSES:
            raise ValueError(f"Нужно ровно {NUM_CLASSES} изображений, найдено {len(self.files)}: {self.root}")
        self.class_names = [p.stem for p in self.files]
        clean_tf = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)), transforms.ToTensor()
        ])
        self.pil_images = []
        self.images = []
        for path in self.files:
            with Image.open(path) as image:
                clean = image.convert("RGB").copy()
            self.pil_images.append(clean)
            self.images.append(clean_tf(clean))
        self.labels = list(range(NUM_CLASSES))
        aug = [
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.RandomCrop(self.img_size, padding=4, padding_mode="reflect"),
        ] if self.augment else []
        self.tf = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)), *aug, transforms.ToTensor()
        ])

    def __len__(self):
        return NUM_CLASSES * self.repeats

    def __getitem__(self, idx):
        cls = int(idx) % NUM_CLASSES
        # Новая аугментация при каждом обращении, оригиналы не изменяются.
        return self.tf(self.pil_images[cls]), cls

    def get_originals(self):
        return torch.stack(self.images).clone().float()
