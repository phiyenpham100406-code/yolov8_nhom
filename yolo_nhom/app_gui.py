"""
GIAO DIỆN DESKTOP (Tkinter) - Nhận diện đối tượng bằng YOLOv8n
Mỗi lần bấm "Nhận diện" chỉ nhận diện ĐÚNG 1 ẢNH đang xem (không ghép kết quả).

Chạy:  python app_gui.py
- "Chọn ảnh..." : chọn 1 hoặc nhiều ảnh (giữ Ctrl để chọn nhiều)
- Ô "Tách ảnh ghép": nếu ảnh là 2 hình ghép trái/phải thì tự tách thành 2 ảnh riêng
- "Nhận diện"   : nhận diện 1 ảnh đang xem;  "Nhận diện tất cả": chạy lần lượt mọi ảnh đã chọn
- "Trước / Sau" : chuyển qua lại giữa các ảnh
"""
import threading
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

TARGETS = {"person": "người", "dog": "chó", "car": "xe hơi",
           "bicycle": "xe đạp", "bench": "ghế ngồi"}
MAX_W, MAX_H = 600, 440      # kích thước khung hiển thị mỗi ảnh


def imread(path):
    """Đọc ảnh, an toàn với đường dẫn có dấu tiếng Việt trên Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path, img):
    ext = Path(path).suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Nhận diện đối tượng - YOLOv8n")
        self.geometry("1280x820")
        self.model = None
        self.paths = []      # đường dẫn các ảnh đã chọn
        self.items = []      # mỗi phần tử: dict(name, src, out, lines)
        self.idx = 0

        # ---- thanh điều khiển
        top = ttk.Frame(self, padding=8); top.pack(fill="x")
        ttk.Button(top, text="Chọn ảnh...", command=self.choose).pack(side="left")
        ttk.Button(top, text="Nhận diện", command=self.run_current).pack(side="left", padx=6)
        ttk.Button(top, text="Nhận diện tất cả", command=self.run_all).pack(side="left")
        ttk.Button(top, text="Lưu ảnh này", command=self.save_one).pack(side="left")
        ttk.Button(top, text="Lưu tất cả", command=self.save_all).pack(side="left", padx=6)

        ttk.Label(top, text="  Ngưỡng conf:").pack(side="left")
        self.conf = tk.DoubleVar(value=0.25)
        self.lbl_conf = ttk.Label(top, text="0.25", width=5)
        ttk.Scale(top, from_=0.01, to=0.9, variable=self.conf, length=170,
                  command=lambda v: self.lbl_conf.config(text=f"{float(v):.2f}")
                  ).pack(side="left")
        self.lbl_conf.pack(side="left")

        self.split = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Tách ảnh ghép 2 hình (trái/phải)", variable=self.split,
                        command=self.load_items).pack(side="left", padx=10)

        # ---- thanh chuyển ảnh
        nav = ttk.Frame(self, padding=(8, 0)); nav.pack(fill="x")
        ttk.Button(nav, text="◀ Trước", command=lambda: self.go(-1)).pack(side="left")
        self.lbl_nav = ttk.Label(nav, text="Chưa có ảnh", width=40, anchor="center")
        self.lbl_nav.pack(side="left", padx=8)
        ttk.Button(nav, text="Sau ▶", command=lambda: self.go(1)).pack(side="left")

        # ---- khu vực ảnh (1 ảnh gốc + 1 ảnh kết quả, tương ứng cùng 1 ảnh)
        mid = ttk.Frame(self, padding=8); mid.pack(fill="both", expand=True)
        left = ttk.LabelFrame(mid, text="Ảnh gốc"); left.pack(side="left", fill="both", expand=True, padx=4)
        right = ttk.LabelFrame(mid, text="Kết quả nhận diện"); right.pack(side="left", fill="both", expand=True, padx=4)
        self.lbl_in = ttk.Label(left); self.lbl_in.pack(expand=True)
        self.lbl_out = ttk.Label(right); self.lbl_out.pack(expand=True)

        # ---- khung danh sách đối tượng (có thanh cuộn)
        bottom = ttk.LabelFrame(self, text="Danh sách đối tượng của ảnh đang xem")
        bottom.pack(fill="both", padx=12, pady=6)
        sb = ttk.Scrollbar(bottom); sb.pack(side="right", fill="y")
        self.txt = tk.Text(bottom, height=10, font=("Consolas", 10), yscrollcommand=sb.set)
        self.txt.pack(fill="both", expand=True); sb.config(command=self.txt.yview)

        self.status = ttk.Label(self, text="Đang tải mô hình yolov8n.pt ...", anchor="w")
        self.status.pack(fill="x", padx=12, pady=(0, 6))
        threading.Thread(target=self.load_model, daemon=True).start()

    # ---------- tiện ích
    def load_model(self):
        self.model = YOLO("yolov8n.pt")
        self.after(0, lambda: self.status.config(
            text=f"Sẵn sàng. Mô hình biết {len(self.model.names)} lớp COCO."))

    def show(self, label, bgr):
        if bgr is None:
            label.configure(image=""); label.image = None
            return
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); im.thumbnail((MAX_W, MAX_H))
        tk_im = ImageTk.PhotoImage(im)
        label.configure(image=tk_im); label.image = tk_im

    def choose(self):
        ps = filedialog.askopenfilenames(
            title="Chọn 1 hoặc nhiều ảnh",
            filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.webp")])
        if ps:
            self.paths = list(ps)
            self.load_items()

    def load_items(self):
        """Tạo danh sách ảnh riêng biệt từ các tệp đã chọn (tách đôi nếu là ảnh ghép)."""
        self.items = []
        for p in self.paths:
            img = imread(p)
            if img is None:
                messagebox.showwarning("Lỗi", f"Không đọc được ảnh:\n{p}")
                continue
            stem = Path(p).stem
            if self.split.get():
                mid = img.shape[1] // 2
                self.items.append(dict(name=f"{stem} - hình trái", src=img[:, : mid - 4], out=None, lines=""))
                self.items.append(dict(name=f"{stem} - hình phải", src=img[:, mid + 4:], out=None, lines=""))
            else:
                self.items.append(dict(name=stem, src=img, out=None, lines=""))
        self.idx = 0
        self.refresh()
        if self.items:
            self.status.config(text=f"Đã nạp {len(self.items)} ảnh. Bấm \"Nhận diện\" để nhận diện ảnh đang xem.")

    def go(self, step):
        if self.items:
            self.idx = (self.idx + step) % len(self.items)
            self.refresh()

    def refresh(self):
        if not self.items:
            self.lbl_nav.config(text="Chưa có ảnh")
            self.show(self.lbl_in, None); self.show(self.lbl_out, None)
            self.txt.delete("1.0", "end")
            return
        it = self.items[self.idx]
        self.lbl_nav.config(text=f"Ảnh {self.idx + 1}/{len(self.items)}: {it['name']}")
        self.show(self.lbl_in, it["src"])
        self.show(self.lbl_out, it["out"])
        self.txt.delete("1.0", "end")
        self.txt.insert("end", it["lines"] or "Chưa nhận diện. Bấm \"Nhận diện\".")

    # ---------- nhận diện
    def detect_one(self, it, c):
        r = self.model.predict(it["src"], conf=c, verbose=False)[0]
        it["out"] = r.plot()
        names = [self.model.names[int(x)] for x in r.boxes.cls]
        lines = [f"{it['name']} | ngưỡng conf = {c} | {len(names)} đối tượng\n"]
        for i, b in enumerate(r.boxes, 1):
            n = self.model.names[int(b.cls[0])]
            tag = f"({TARGETS[n]})" if n in TARGETS else "<-- ngoài 5 lớp mục tiêu"
            lines.append(f"{i:>3}. {n:<14} conf={float(b.conf[0]):.2f} {tag}")
        cnt = Counter(names)
        lines.append("\nKiểm tra 5 lớp: " + ", ".join(f"{vi}={cnt[k]}" for k, vi in TARGETS.items()))
        it["lines"] = "\n".join(lines)

    def _ready(self):
        if not self.items:
            messagebox.showinfo("Thông báo", "Hãy chọn ảnh trước.")
            return False
        if self.model is None:
            messagebox.showinfo("Thông báo", "Mô hình đang tải, đợi vài giây.")
            return False
        return True

    def run_current(self):
        """Chỉ nhận diện 1 ảnh đang xem."""
        if not self._ready():
            return
        c = round(self.conf.get(), 2)
        it = self.items[self.idx]
        self.status.config(text=f"Đang nhận diện: {it['name']} ...")
        self.update_idletasks()
        self.detect_one(it, c)
        self.refresh()
        self.status.config(text=f"Hoàn tất ảnh {self.idx + 1}/{len(self.items)} (conf = {c}).")

    def run_all(self):
        """Nhận diện lần lượt từng ảnh (mỗi ảnh một kết quả riêng)."""
        if not self._ready():
            return
        c = round(self.conf.get(), 2)
        for k, it in enumerate(self.items, 1):
            self.status.config(text=f"Đang nhận diện {k}/{len(self.items)} ...")
            self.update_idletasks()
            self.detect_one(it, c)
        self.refresh()
        self.status.config(text=f"Hoàn tất {len(self.items)} ảnh (conf = {c}).")

    # ---------- lưu
    def save_one(self):
        if not self.items or self.items[self.idx]["out"] is None:
            return messagebox.showinfo("Thông báo", "Ảnh này chưa có kết quả để lưu.")
        it = self.items[self.idx]
        p = filedialog.asksaveasfilename(defaultextension=".jpg", initialfile=f"{it['name']}_ketqua.jpg",
                                         filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
        if p and imwrite(p, it["out"]):
            self.status.config(text=f"Đã lưu: {p}")

    def save_all(self):
        done = [it for it in self.items if it["out"] is not None]
        if not done:
            return messagebox.showinfo("Thông báo", "Chưa có kết quả để lưu.")
        d = filedialog.askdirectory(title="Chọn thư mục lưu tất cả ảnh kết quả")
        if d:
            for it in done:
                imwrite(str(Path(d) / f"{it['name']}_ketqua.jpg"), it["out"])
            self.status.config(text=f"Đã lưu {len(done)} ảnh vào: {d}")


if __name__ == "__main__":
    App().mainloop()
