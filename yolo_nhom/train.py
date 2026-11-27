"""Huấn luyện (fine-tune) YOLOv8n để nhận diện CẦU TRƯỢT (lớp không có trong COCO).
Chạy:  python train.py
Kết quả: runs/detect/cau_truot/weights/best.pt
"""
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent.resolve()
CLASSES = ["slide"]          # thêm lớp khác nếu muốn, vd: ["slide", "swing"]

def make_yaml():
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    text = (f"path: {(ROOT / 'dataset').as_posix()}\n"
            f"train: images/train\nval: images/val\nnames:\n{names}\n")
    (ROOT / "data.yaml").write_text(text, encoding="utf-8")
    return ROOT / "data.yaml"

if __name__ == "__main__":      # BẮT BUỘC trên Windows
    data = make_yaml()
    model = YOLO("yolov8n.pt")  # dùng trọng số pretrained làm điểm xuất phát
    model.train(
        data=str(data),
        epochs=50,        # ít ảnh -> 50-100; GPU mạnh có thể tăng
        imgsz=640,
        batch=8,          # máy yếu/hết RAM: giảm xuống 4
        workers=0,        # tránh lỗi DataLoader trên Windows
        patience=20,      # dừng sớm nếu không cải thiện
        project=str(ROOT / "runs"),
        name="cau_truot",
        exist_ok=True,
    )
    metrics = model.val()
    print("mAP50 =", metrics.box.map50, "| mAP50-95 =", metrics.box.map)
