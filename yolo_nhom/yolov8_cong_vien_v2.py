"""
YOLOv8n - ẢNH CÓ CẦU TRƯỢT Ở CẢ 2 HÌNH (trái/phải)

Chạy:
    python yolov8_cong_vien_v2.py --img anh_ghep2.png
    # (tuỳ chọn) khai báo vị trí cầu trượt x1,y1,x2,y2 (toạ độ trong từng nửa ảnh)
    # để xem mô hình gán cầu trượt thành lớp nào:
    python yolov8_cong_vien_v2.py --img anh_ghep2.png --slide1 375,65,508,295 --slide2 336,205,502,400

Kết quả lưu ở thư mục ket_qua_v2/
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

TARGETS = {"person": "người", "dog": "chó", "car": "xe hơi",
           "bicycle": "xe đạp", "bench": "ghế ngồi"}


def split_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    mid = img.shape[1] // 2
    return img[:, : mid - 4], img[:, mid + 4:]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def analyze(model, im, name, conf, out_dir, slide_box=None):
    r = model.predict(im, conf=conf, verbose=False)[0]
    print(f"\n=== {name} | conf >= {conf} ===")
    cnt = Counter()
    for i, b in enumerate(r.boxes, 1):
        n = model.names[int(b.cls[0])]
        cnt[n] += 1
        box = list(map(int, b.xyxy[0]))
        extra = ""
        if slide_box:
            v = iou(box, slide_box)
            if v > 0.1:
                extra = f"  <-- TRÙNG VÙNG CẦU TRƯỢT (IoU={v:.2f})"
        print(f"  {i:>2}. {n:<14} conf={float(b.conf[0]):.2f} box={box}{extra}")
    print("  Đếm theo lớp:", dict(cnt) if cnt else "không có")
    if conf >= 0.25:
        print("  5 lớp mục tiêu:", {vi: cnt[k] for k, vi in TARGETS.items()})
    img = r.plot()
    if slide_box:  # vẽ khung cầu trượt thật (màu trắng) để đối chiếu
        cv2.rectangle(img, tuple(slide_box[:2]), tuple(slide_box[2:]), (255, 255, 255), 2)
        cv2.putText(img, "slide (thuc te)", (slide_box[0], max(15, slide_box[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    f = out_dir / f"{name}_conf{conf}.jpg"
    cv2.imwrite(str(f), img)
    print("  Đã lưu:", f)


def parse_box(s):
    return list(map(int, s.split(","))) if s else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--slide1", help="x1,y1,x2,y2 cầu trượt ở hình trái")
    ap.add_argument("--slide2", help="x1,y1,x2,y2 cầu trượt ở hình phải")
    a = ap.parse_args()

    out = Path("ket_qua_v2"); out.mkdir(exist_ok=True)
    model = YOLO("yolov8n.pt")
    print("Lớp 'slide' có trong COCO?", "slide" in model.names.values())

    im1, im2 = split_image(a.img)
    for name, im, sb in (("hinh1", im1, parse_box(a.slide1)),
                         ("hinh2", im2, parse_box(a.slide2))):
        analyze(model, im, name, 0.25, out, sb)   # ngưỡng thường
        analyze(model, im, name, 0.05, out, sb)   # ngưỡng thấp: soi cầu trượt bị gán nhãn gì


if __name__ == "__main__":
    main()
