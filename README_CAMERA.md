# Chương trình nhận diện trái cây qua Camera

## Mô tả
Chương trình sử dụng mạng CNN đã được train để nhận diện trái cây real-time qua camera. Model có thể nhận diện 131 loại trái cây và rau quả khác nhau.

## Cài đặt

### 1. Kích hoạt virtual environment
```bash
source fruit_env/bin/activate
```

### 2. Cài đặt thư viện (nếu chưa cài)
```bash
pip install -r requirements.txt
```

## Cách sử dụng

### Chạy chương trình camera
```bash
python camera_detection.py
```

Hoặc sử dụng script wrapper:
```bash
python run_camera.py
```

### Điều khiển
- **Đưa trái cây vào camera**: Chương trình sẽ tự động nhận diện
- **Nhấn 'q'**: Thoát chương trình

## Tính năng

- ✅ Nhận diện real-time qua camera
- ✅ Hiển thị tên trái cây và độ tin cậy
- ✅ Hỗ trợ 131 loại trái cây/rau quả
- ✅ Giao diện trực quan với OpenCV
- ✅ Mirror effect (lật ảnh) để dễ sử dụng

## Danh sách trái cây được hỗ trợ

Model có thể nhận diện các loại trái cây sau:
- Các loại táo: Braeburn, Golden, Granny Smith, Red Delicious...
- Các loại nho: Blue, Pink, White...
- Các loại cam quýt: Orange, Lemon, Lime, Mandarine...
- Các loại quả mọng: Strawberry, Blueberry, Raspberry...
- Và nhiều loại khác: Banana, Mango, Pineapple, Watermelon...

## Yêu cầu hệ thống

- Python 3.8+
- Camera (webcam)
- Các thư viện: TensorFlow, OpenCV, NumPy

## Cấu trúc file

```
Fruit/
├── models/
│   └── fruit_model_full.h5      # Model đã train
├── camera_detection.py          # Chương trình chính
├── run_camera.py               # Script chạy
├── extract_classes.py          # Script lấy danh sách classes
├── fruit_classes.txt           # Danh sách classes
└── README_CAMERA.md           # Hướng dẫn này
```

## Troubleshooting

### Lỗi không mở được camera
- Kiểm tra camera có hoạt động không
- Đảm bảo không có ứng dụng nào khác đang sử dụng camera

### Lỗi import TensorFlow
- Đảm bảo đã kích hoạt virtual environment
- Cài đặt lại TensorFlow: `pip install tensorflow`

### Model không load được
- Kiểm tra file `models/fruit_model_full.h5` có tồn tại không
- Đảm bảo model đã được train thành công

## Tối ưu hóa

Để có kết quả tốt nhất:
- Đảm bảo ánh sáng đủ
- Đưa trái cây gần camera
- Giữ trái cây ổn định trong khung hình
- Sử dụng background đơn giản

## Liên hệ

Nếu có vấn đề gì, hãy kiểm tra log lỗi hoặc liên hệ để được hỗ trợ.
