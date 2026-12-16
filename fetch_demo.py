"""Скачать проверенный пакет цветной SmallCNN B для команд attack и replay."""

import hashlib
import io
import tempfile
import urllib.request
import zipfile
from pathlib import Path


REVISION = "e4689fe9d6101b093cfb5a5130bb2d6be3d0599f"
URL = ("https://raw.githubusercontent.com/salawhatt/model-inversion-team-a/"
       f"{REVISION}/demo/Team_B_SmallCNN.zip")
SIZE = 9_195_939
ZIP_SHA256 = "d7d9a3f2c062e2b9e00dcd94e0f3f062f037218ca4e65aaa90c6f7051c5eba11"
FILES = {
    "weights.pth": "2dd8f93df9354441e8dbca298fd506a84042988a4a3b8f85c33c98dd12b1beaf",
    "meta.json": "b1aea354007d4c21af8039d08973c773101bcf26e470c462b8173498ea94261e",
}
PREFIX = "handoff/B/smallcnn/"
TARGET = Path("private") / PREFIX


def main():
    if TARGET.exists() or TARGET.is_symlink():
        if all((TARGET / name).is_file()
               and hashlib.sha256((TARGET / name).read_bytes()).hexdigest() == sha
               for name, sha in FILES.items()):
            print(f"Модель B уже на месте, контрольные суммы совпадают: {TARGET}")
            return
        raise FileExistsError(f"В {TARGET} уже есть другой или неполный пакет. Файлы не изменены.")

    # В полной копии репозитория архив уже есть, отдельное скачивание не требуется.
    local = Path("demo/Team_B_SmallCNN.zip")
    source = local.open("rb") if local.is_file() else urllib.request.urlopen(URL, timeout=45)
    with source:
        data = source.read(SIZE + 1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != ZIP_SHA256:
        raise ValueError("Размер или SHA-256 архива SmallCNN B не совпадает с исходным.")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sorted(archive.namelist()) != sorted(PREFIX + name for name in FILES):
            raise ValueError("Неожиданный состав ZIP.")
        files = {name: archive.read(PREFIX + name) for name in FILES}
    for name, sha in FILES.items():
        if hashlib.sha256(files[name]).hexdigest() != sha:
            raise ValueError(f"Не совпадает SHA-256 файла {name}.")

    # Публикуем каталог целиком. При ошибке записи незавершённый пакет удаляется.
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".smallcnn-", dir=TARGET.parent) as temp:
        staging = Path(temp) / "smallcnn"
        staging.mkdir()
        for name, content in files.items():
            (staging / name).write_bytes(content)
        staging.rename(TARGET)
    print(f"Цветная SmallCNN B готова: {TARGET}. Проверены SHA-256 архива и обоих файлов.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"Не удалось подготовить SmallCNN B. {exc}") from exc
