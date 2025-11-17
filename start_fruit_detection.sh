#!/bin/bash

echo "=== FRUIT DETECTION SYSTEM ==="
echo "Khởi động hệ thống nhận diện trái cây..."

# Kiểm tra virtual environment
if [ ! -d "fruit_env" ]; then
    echo "❌ Không tìm thấy virtual environment!"
    echo "Hãy chạy: python3 -m venv fruit_env"
    exit 1
fi

# Kích hoạt virtual environment
source fruit_env/bin/activate

# Kiểm tra model
if [ ! -f "models/fruit_model_full.h5" ]; then
    echo "❌ Không tìm thấy model!"
    echo "Hãy đảm bảo file models/fruit_model_full.h5 tồn tại"
    exit 1
fi

echo "✅ Model found: models/fruit_model_full.h5"

# Kiểm tra camera có sẵn không
echo "Kiểm tra camera..."
if [ -e /dev/video0 ]; then
    echo "✅ Camera detected, starting real-time detection..."
    python camera_detection.py
else
    echo "⚠️  Không tìm thấy camera, chạy test với ảnh tĩnh..."
    python test_image_detection.py
fi

echo "Chương trình đã kết thúc."
