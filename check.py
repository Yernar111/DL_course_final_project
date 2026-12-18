import hashlib
from pathlib import Path
from PIL import Image
import numpy as np

def file_hashes(folder: Path):
    hashes = {}
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            hashes.setdefault(h, []).append(str(p))
    return hashes

def dhash(path: Path, size=8):
    img = Image.open(path).convert("L").resize((size + 1, size))
    arr = np.asarray(img)
    return tuple((arr[:, 1:] > arr[:, :-1]).flatten())

train_dir, val_dir = Path("data/train"), Path("data/val")

# 1. Размеры сплитов
train_imgs = [p for p in train_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
val_imgs = [p for p in val_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
print(f"Train: {len(train_imgs)} | Val: {len(val_imgs)}")

# 2. Точные дубликаты (SHA-256)
h_train = file_hashes(train_dir)
h_val = file_hashes(val_dir)
exact_overlap = set(h_train) & set(h_val)
print(f"Точных совпадений train <-> val: {len(exact_overlap)}")

# 3. Почти-дубликаты (по измененному размеру/сжатию/яркости)
dh_train = {dhash(p) for p in train_imgs}
near_hits = sum(dhash(p) in dh_train for p in val_imgs)
print(f"Почти-дубликатов val в train (dhash): {near_hits}/{len(val_imgs)}")
