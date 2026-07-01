import random
import shutil
from pathlib import Path

random.seed(42)

RAW_DIR = Path("data/raw/2750")
OUT_DIR = Path("data")

SPLITS = {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15,
}

for split in SPLITS:
    split_dir = OUT_DIR / split

    if split_dir.exists() and split_dir.is_dir():
        shutil.rmtree(split_dir)

    split_dir.mkdir(parents=True, exist_ok=True)

for class_dir in RAW_DIR.iterdir():
    if not class_dir.is_dir():
        continue

    images = list(class_dir.glob("*.jpg"))
    random.shuffle(images)

    total = len(images)
    train_end = int(total * SPLITS["train"])
    val_end = train_end + int(total * SPLITS["val"])

    split_images = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:],
    }

    for split, files in split_images.items():
        target_class_dir = OUT_DIR / split / class_dir.name
        target_class_dir.mkdir(parents=True, exist_ok=True)

        for file in files:
            shutil.copy2(file, target_class_dir / file.name)

        print(f"{split}/{class_dir.name}: {len(files)}")

print("Разбиение датасета завершено.")