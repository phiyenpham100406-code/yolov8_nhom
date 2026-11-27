# Huấn luyện YOLOv8n nhận diện CẦU TRƯỢT

Mục tiêu: yolov8n.pt gốc không có lớp "slide". Ta fine-tune để mô hình nhận ra cầu trượt,
sau đó chạy kết hợp với mô hình COCO để nhận đủ: người, chó, xe hơi, xe đạp, ghế, cầu trượt.

## Bước 1. Thu thập ảnh
- Tối thiểu ~100 ảnh cầu trượt (khuyến nghị 200-300) để kết quả tạm ổn.
- Đa dạng: góc chụp, ánh sáng, khoảng cách, nền (sân chơi, công viên, có/không có trẻ em).
- Nguồn: tự chụp, Google Images, Roboflow Universe (tìm "playground slide" – có dataset gán nhãn sẵn).
- Lưu ảnh vào `raw/images/`.

## Bước 2. Gán nhãn (vẽ khung quanh cầu trượt)
Chọn 1 công cụ:
- Roboflow (web, dễ nhất): tạo project "Object Detection" -> upload -> vẽ khung lớp `slide`
  -> Generate -> Export định dạng **YOLOv8** -> giải nén, copy vào `dataset/` (đã chia train/valid).
  Lưu ý Roboflow đặt tên thư mục `valid`; hãy đổi thành `val` hoặc sửa `train.py`.
- LabelImg / CVAT / Label Studio: xuất nhãn dạng YOLO (.txt) vào `raw/labels/`.

File nhãn .txt cùng tên với ảnh, mỗi dòng 1 đối tượng:
    0 x_tâm y_tâm rộng cao      (tọa độ chuẩn hóa 0-1, 0 = lớp slide)

## Bước 3. Chia train/val (nếu tự gán nhãn)
    python split_dataset.py
Cấu trúc cuối cùng:
    dataset/images/train, dataset/images/val
    dataset/labels/train, dataset/labels/val

## Bước 4. Huấn luyện
    pip install -r requirements.txt
    python train.py
(hoặc F5 -> "2. Huan luyen")
- Trên CPU: 100-200 ảnh x 50 epoch mất khoảng 20-60 phút. Có GPU NVIDIA sẽ nhanh hơn nhiều.
- Hết RAM -> giảm `batch` (4 hoặc 2) hoặc `imgsz=480`.
- Kết quả: `runs/cau_truot/weights/best.pt`, cùng biểu đồ `results.png`, `confusion_matrix.png`.

## Bước 5. Chạy thử với mô hình mới
    python predict_custom.py --img anh_ghep.png --split
Ảnh kết quả ở `ket_qua_train/`: khung COCO (người, chó, xe...) + khung `slide` của mô hình tự huấn luyện.

## Đọc kết quả huấn luyện
- precision / recall / mAP50 càng gần 1 càng tốt. mAP50 > 0.7 là khá với dataset nhỏ.
- Train loss giảm nhưng val loss tăng -> overfit: thêm ảnh, giảm epochs.
- Nên dùng ảnh KHÁC với ảnh dùng để huấn luyện khi kiểm tra cuối.

## Lưu ý để đưa vào báo cáo
- Mô hình train riêng chỉ biết "slide" (head được khởi tạo lại), nên phải chạy song song với yolov8n COCO.
  Muốn 1 mô hình biết cả 80 lớp + slide thì phải gộp dữ liệu COCO với dữ liệu cầu trượt (nặng hơn nhiều).
- So sánh: trước huấn luyện (bỏ sót / đoán nhầm) và sau huấn luyện (nhận đúng "slide") + mAP.
