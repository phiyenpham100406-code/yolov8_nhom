"""
ĐỀ TÀI: NHẬN DIỆN ĐỐI TƯỢNG BẰNG YOLOv8 (yolov8n.pt)

- Đầu vào: 1 ảnh ghép gồm 2 hình (trái/phải) hoặc 2 ảnh riêng biệt.
- Hình 1: người, chó, xe hơi, xe đạp, ghế ngồi  (đều thuộc 80 lớp COCO)
- Hình 2: như trên + CẦU TRƯỢT (KHÔNG thuộc COCO) -> xem mô hình phản ứng thế nào.

Cài đặt:  pip install ultralytics opencv-python
Chạy:
    python yolov8_cong_vien.py --img anh_ghep.png            # ảnh ghép 2 hình
    python yolov8_cong_vien.py --img1 hinh1.jpg --img2 hinh2.jpg   # 2 ảnh riêng
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

# 5 lớp cần quan tâm (tên theo COCO)
TARGETS = {"person": "người", "dog": "chó", "car": "xe hơi",
           "bicycle": "xe đạp", "bench": "ghế ngồi"}


def split_image(path):
    """Cắt ảnh ghép thành 2 nửa trái/phải (bỏ dải ngăn ở giữa)."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    mid = w // 2
    return img[:, : mid - 4], img[:, mid + 4:]


def run(model, image, title, conf, out_file, only_targets=False):
    r = model.predict(source=image, conf=conf, verbose=False)[0]
    names = [model.names[int(c)] for c in r.boxes.cls]

    print(f"\n=== {title} | conf >= {conf} ===")
    if not names:
        print("  -> Không phát hiện đối tượng nào.")
    for i, box in enumerate(r.boxes, 1):
        n = model.names[int(box.cls[0])]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        tag = f" ({TARGETS[n]})" if n in TARGETS else "  <-- ngoài 5 lớp mục tiêu"
        print(f"  {i:>2}. {n:<14} conf={float(box.conf[0]):.2f}  "
              f"box=({x1},{y1},{x2},{y2}){tag}")

    cnt = Counter(names)
    print("  Đếm theo lớp:", dict(cnt) if cnt else "không có")
    if only_targets:
        print("  Kiểm tra 5 lớp mục tiêu:")
        for k, vi in TARGETS.items():
            print(f"    - {k:<8} ({vi}): {'CÓ' if cnt[k] else 'KHÔNG'} ({cnt[k]})")

    cv2.imwrite(out_file, r.plot())
    print(f"  Đã lưu: {out_file}")
    return cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", help="Ảnh ghép gồm 2 hình trái/phải")
    ap.add_argument("--img1", help="Hình 1 (riêng)")
    ap.add_argument("--img2", help="Hình 2 (riêng, có cầu trượt)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="ket_qua")
    a = ap.parse_args()

    if a.img:
        im1, im2 = split_image(a.img)
    elif a.img1 and a.img2:
        im1, im2 = cv2.imread(a.img1), cv2.imread(a.img2)
    else:
        ap.error("Cần --img hoặc cả --img1 và --img2")

    Path(a.out).mkdir(exist_ok=True)
    model = YOLO("yolov8n.pt")  # tự tải nếu chưa có
    print(f"yolov8n biết {len(model.names)} lớp COCO. "
          f"'slide' (cầu trượt) có trong danh sách? ->",
          "slide" in model.names.values())

    # --- Hình 1: 5 đối tượng thuộc COCO
    run(model, im1, "HÌNH 1 (5 đối tượng COCO)", a.conf,
        f"{a.out}/hinh1_conf{a.conf}.jpg", only_targets=True)

    # --- Hình 2: 5 đối tượng + cầu trượt (ngoài danh sách)
    run(model, im2, "HÌNH 2 (+ cầu trượt)", a.conf,
        f"{a.out}/hinh2_conf{a.conf}.jpg", only_targets=True)

    # --- Hạ ngưỡng để xem mô hình 'đoán' cầu trượt thành gì
    run(model, im2, "HÌNH 2 - hạ ngưỡng để soi cầu trượt", 0.05,
        f"{a.out}/hinh2_conf0.05.jpg")

    print("\nKẾT LUẬN GỢI Ý: YOLOv8n không có lớp 'slide/cầu trượt' nên sẽ "
          "bỏ sót, hoặc (ở conf thấp) gán nhầm sang lớp có hình dáng gần giống "
          "với độ tin cậy thấp.")


if __name__ == "__main__":
    main()
