"""Dùng CẢ 2 mô hình trên cùng 1 ảnh:
 - yolov8n.pt : 80 lớp COCO (người, chó, xe, xe đạp, ghế...)
 - best.pt    : mô hình tự huấn luyện (cầu trượt)
Chạy:  python predict_custom.py --img anh_ghep.png [--split]
"""
import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--img", required=True)
ap.add_argument("--weights", default=str(ROOT / "runs/cau_truot/weights/best.pt"))
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--split", action="store_true", help="ảnh ghép 2 hình -> xử lý riêng từng nửa")
a = ap.parse_args()

coco, custom = YOLO("yolov8n.pt"), YOLO(a.weights)
img = cv2.imread(a.img)
parts = [img]
if a.split:
    w = img.shape[1] // 2
    parts = [img[:, : w - 4], img[:, w + 4:]]

out_dir = ROOT / "ket_qua_train"; out_dir.mkdir(exist_ok=True)
for i, im in enumerate(parts, 1):
    r1 = coco.predict(im, conf=a.conf, verbose=False)[0]
    r2 = custom.predict(im, conf=a.conf, verbose=False)[0]
    print(f"\n--- Hình {i} ---")
    for tag, m, r in (("COCO", coco, r1), ("TỰ HUẤN LUYỆN", custom, r2)):
        for b in r.boxes:
            print(f"  [{tag}] {m.names[int(b.cls[0])]:<12} conf={float(b.conf[0]):.2f}")
    merged = r2.plot(img=r1.plot())      # vẽ chồng kết quả 2 mô hình
    f = out_dir / f"hinh{i}.jpg"; cv2.imwrite(str(f), merged); print("  Đã lưu:", f)
