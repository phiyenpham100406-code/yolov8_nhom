"""
GIAO DIỆN WEB (Gradio) - chạy được trên Colab hoặc máy cá nhân.
Cài:  pip install gradio ultralytics
Chạy: python app_gradio.py     (Colab: sẽ hiện link công khai https://xxxx.gradio.live)
"""
from collections import Counter

import gradio as gr
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
TARGETS = {"person": "người", "dog": "chó", "car": "xe hơi",
           "bicycle": "xe đạp", "bench": "ghế ngồi"}


def detect(image, conf, split):
    if image is None:
        return [], "Hãy tải ảnh lên."
    parts = [image]                      # image là numpy RGB
    if split:
        mid = image.shape[1] // 2
        parts = [image[:, : mid - 4], image[:, mid + 4:]]
    plots, lines = [], []   # mỗi ảnh một kết quả riêng
    for k, im in enumerate(parts, 1):
        r = model.predict(im[:, :, ::-1], conf=conf, verbose=False)[0]   # RGB -> BGR
        plots.append(r.plot()[:, :, ::-1])                               # BGR -> RGB
        names = [model.names[int(c)] for c in r.boxes.cls]
        lines.append(f"--- Hình {k}: {len(names)} đối tượng ---")
        for i, b in enumerate(r.boxes, 1):
            n = model.names[int(b.cls[0])]
            tag = f"({TARGETS[n]})" if n in TARGETS else "<-- ngoài 5 lớp mục tiêu"
            lines.append(f"{i:>3}. {n:<14} conf={float(b.conf[0]):.2f} {tag}")
        cnt = Counter(names)
        lines.append("Kiểm tra 5 lớp: " + ", ".join(f"{vi}={cnt[k2]}" for k2, vi in TARGETS.items()))
        lines.append("")
    captions = [f"Hình {k}" for k in range(1, len(plots) + 1)]
    return list(zip(plots, captions)), "\n".join(lines)


demo = gr.Interface(
    fn=detect,
    inputs=[gr.Image(type="numpy", label="Ảnh đầu vào"),
            gr.Slider(0.01, 0.9, value=0.25, step=0.01, label="Ngưỡng conf (thấp = soi đối tượng lạ)"),
            gr.Checkbox(value=False, label="Tách ảnh ghép 2 hình (trái/phải) thành 2 ảnh riêng")],
    outputs=[gr.Gallery(label="Kết quả nhận diện (từng ảnh riêng)", columns=2), gr.Textbox(label="Danh sách đối tượng", lines=14)],
    title="Nhận diện đối tượng bằng YOLOv8n",
    description="Thử kéo ngưỡng conf xuống 0.05 để xem mô hình phản ứng thế nào với cầu trượt (không có trong 80 lớp COCO).",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(share=True)     # share=True để có link public khi chạy trên Colab
