# Nhận diện đối tượng bằng YOLOv8n - Hướng dẫn chạy cho cả nhóm

## Bước 1. Chuẩn bị
- Cài Python 3.9 trở lên (tick "Add Python to PATH" khi cài; Tkinter đã đi kèm Python trên Windows).
- Giải nén file zip, mở thư mục `yolo_nhom` bằng VS Code (File > Open Folder).
  Lưu ý: phải mở đúng thư mục có file `app_gui.py` ngay bên trong.

## Bước 2. Cài thư viện (chỉ làm 1 lần, cần mạng)
    pip install -r requirements.txt

## Bước 3. Chạy
Cách dễ nhất: bấm F5 trong VS Code và chọn cấu hình. Hoặc gõ lệnh trong Terminal:

| Mục đích | Lệnh |
|---|---|
| Giao diện đồ họa (nên dùng) | `python app_gui.py` |
| Nhận diện dòng lệnh, ảnh ghép 2 | `python yolov8_cong_vien_v2.py --img anh_ghep2.png` |
| Nhận diện dòng lệnh, ảnh ghép 1 | `python yolov8_cong_vien.py --img anh_ghep.png` |
| Giao diện web (Gradio) | `python app_gradio.py` |

Lần chạy đầu sẽ tự tải `yolov8n.pt` (~6 MB), cần mạng.

## Cách dùng giao diện app_gui.py
1. "Chọn ảnh..." (chọn 1 hoặc nhiều ảnh, giữ Ctrl để chọn nhiều).
2. Nếu ảnh là 2 hình ghép trái/phải thì tick "Tách ảnh ghép 2 hình" để tách thành 2 ảnh riêng.
3. Kéo "Ngưỡng conf" (0.25 = thường; 0.05 = soi đối tượng lạ như cầu trượt).
4. Bấm "Nhận diện" để nhận diện ĐÚNG 1 ảnh đang xem (hoặc "Nhận diện tất cả" để chạy lần lượt mọi ảnh). Dùng "Trước / Sau" để chuyển ảnh. "Lưu ảnh này" / "Lưu tất cả" để lưu kết quả.

## Các tệp
- `app_gui.py`: giao diện Tkinter (từng ảnh riêng)
- `app_gradio.py`: giao diện web
- `yolov8_cong_vien.py`, `yolov8_cong_vien_v2.py`: nhận diện bằng dòng lệnh
- `anh_ghep.png`, `anh_ghep2.png`: ảnh thử nghiệm
- `train.py`, `split_dataset.py`, `predict_custom.py`, `HUONG_DAN_HUAN_LUYEN.md`: phần mở rộng huấn luyện (không bắt buộc)

## Lỗi thường gặp
- `can't open file ...py`: chưa `cd` vào đúng thư mục (dùng lệnh `dir` kiểm tra có `app_gui.py`).
- `No module named ...`: chưa chạy `pip install -r requirements.txt`.
