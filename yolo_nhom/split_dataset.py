"""Chia raw/images + raw/labels thành train (80%) / val (20%) trong thư mục dataset/.
Bỏ qua nếu bạn export từ Roboflow đã chia sẵn."""
import random, shutil
from pathlib import Path

ROOT = Path(__file__).parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
imgs = [p for p in (ROOT / "raw/images").iterdir() if p.suffix.lower() in IMG_EXT]
random.seed(42); random.shuffle(imgs)
n_val = max(1, int(len(imgs) * 0.2))

for i, img in enumerate(imgs):
    split = "val" if i < n_val else "train"
    lbl = ROOT / "raw/labels" / (img.stem + ".txt")
    if not lbl.exists():
        print("Bỏ qua (chưa có nhãn):", img.name); continue
    shutil.copy(img, ROOT / f"dataset/images/{split}" / img.name)
    shutil.copy(lbl, ROOT / f"dataset/labels/{split}" / lbl.name)
print(f"Xong: {len(imgs)-n_val} ảnh train, {n_val} ảnh val")
