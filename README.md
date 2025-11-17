# 🍎 Fruit Detection & Classification Project

Đồ án môn Xử lý ảnh: Xây dựng mô hình CNN và YOLO để nhận diện và phân loại trái cây.

## 📋 Mô tả

Project sử dụng hai phương pháp chính:
- **CNN Classification**: Phân loại trái cây từ ảnh đã crop
- **YOLO Detection**: Phát hiện và nhận diện trái cây trong ảnh/video real-time

## 🚀 Cài đặt

### 1. Clone repository
```bash
git clone <your-repo-url>
cd Fruit
```

### 2. Tạo virtual environment
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate     # Windows
```

### 3. Cài đặt dependencies
```bash
pip install -r requirements.txt
```

### 4. Tải pre-trained models
- Đặt file `fruit_model_full.h5` vào thư mục `models/`
- File `yolov8s.pt` sẽ được tự động tải khi chạy training

## 📁 Cấu trúc project

```
Fruit/
├── data/                   # Dataset (không upload lên git)
├── models/                 # Trained models
│   └── fruit_model_full.h5
├── src/                    # Source code chính
├── notebooks/              # Jupyter notebooks
├── results/                # Kết quả training
├── runs/                   # YOLO training outputs
├── docs/                   # Tài liệu
├── train_yolo_complete.py  # YOLO training script
├── web_predictor.py        # Streamlit web app
├── fruit_camera_*.py       # Camera detection scripts
├── fruit_classes.txt       # 131 fruit classes
└── requirements.txt        # Dependencies
```

## 🎯 Sử dụng

### Web Interface (Streamlit)
```bash
streamlit run web_predictor.py
```

### Camera Detection
```bash
python fruit_camera_yolo.py
```

### Training YOLO Model
```bash
python train_yolo_complete.py
```

## 📊 Dataset

- **Fruits-360 dataset**: 131 loại trái cây và rau củ
- **90,483 hình ảnh** (100x100 pixels)
- Bao gồm: Apple, Banana, Orange, Mango, Avocado, v.v.

## 🛠️ Công nghệ sử dụng

- **TensorFlow/Keras**: CNN classification
- **Ultralytics YOLO**: Object detection
- **OpenCV**: Computer vision
- **Streamlit**: Web interface
- **Matplotlib**: Visualization
- **NumPy/Pandas**: Data processing

## 📈 Kết quả

- **CNN Model**: Accuracy > 95% trên test set
- **YOLO Model**: mAP@0.5 > 90% cho fruit detection
- **Real-time**: 30+ FPS trên GPU

## 🔧 Cấu hình

### Yêu cầu hệ thống
- Python 3.8+
- RAM: 8GB+ (khuyến nghị)
- GPU: CUDA-compatible (tùy chọn)
- Webcam (cho camera detection)

### GPU Support
Để sử dụng GPU, cài thêm:
```bash
pip install tensorflow[and-cuda]  # TensorFlow GPU
```

## 📝 Scripts chính

- `train_yolo_complete.py`: Training YOLOv8 model
- `web_predictor.py`: Web app với Streamlit
- `fruit_camera_yolo.py`: Real-time camera detection
- `fruit_camera_advanced.py`: Advanced camera features
- `predict_upload.py`: Batch prediction script

## 🤝 Đóng góp

1. Fork project
2. Tạo feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Tạo Pull Request

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

## 👥 Tác giả

- **Tên tác giả** - [GitHub Profile](https://github.com/username)

## 🙏 Acknowledgments

- [Fruits-360 Dataset](https://www.kaggle.com/moltean/fruits)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [TensorFlow](https://tensorflow.org)
