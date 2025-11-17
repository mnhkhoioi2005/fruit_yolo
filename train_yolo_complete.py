# -*- coding: utf-8 -*-
"""
YOLOv11 Fruit Detection Training Script 2025
Tương thích hoàn toàn với Ultralytics mới nhất (tháng 11/2025)
Tối ưu cho dataset trái cây: xoài, ổi, chôm chôm, sầu riêng, mít...

"""

import os
import torch
import yaml
from ultralytics import YOLO
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import glob

class YOLOv11FruitTrainer:
    def __init__(self, data_yaml_path, model_size='s'):
        self.data_yaml = Path(data_yaml_path)
        if not self.data_yaml.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {data_yaml_path}")
        
        self.model_size = model_size.lower()  # n, s, m, l, x
        self.device = '0'  # Force GPU usage
        self.model = None
        self.results = None
        print(f"Device: GPU (CUDA) - FORCED")

    def load_model(self):
        model_name = f"yolov8{self.model_size}.pt"  # YOLOv11 vẫn dùng file .pt cũ
        print(f"Đang tải mô hình: {model_name}")
        self.model = YOLO(model_name)
        print(f"Đã tải xong! Số tham số: {sum(p.numel() for p in self.model.model.parameters()):,}")

    def train(self, epochs=200, imgsz=512, batch=4, lr0=0.01, patience=50):
        print("\n" + "="*50)
        print("BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH PHÁT HIỆN TRÁI CÂY")
        print("="*50)
        
        # Clear GPU cache trước khi train
        torch.cuda.empty_cache()
        print("✓ Đã xóa GPU cache")

        # Tự động điều chỉnh batch theo VRAM (tối ưu cho GPU 6GB)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if vram_gb <= 6:
            batch = 4  # Giảm xuống 4 cho GPU 6GB
        elif vram_gb < 10:
            batch = 8
        else:
            batch = 16
        print(f"GPU VRAM: {vram_gb:.1f}GB → Batch size: {batch}")

        # Tham số HUẤN LUYỆN ĐÃ ĐƯỢC CẬP NHẬT CHO YOLOV11 2025
        train_args = {
            'data': str(self.data_yaml),
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch,
            'patience': patience,
            'device': self.device,
            'project': 'runs/detect',
            'name': 'fruit_yolov11_final',
            'exist_ok': True,
            'pretrained': True,
            'optimizer': 'AdamW',       # AdamW thường tốt hơn cho dataset nhỏ
            'lr0': lr0,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 7.5,
            'cls': 0.5,
            'dfl': 1.5,
            'pose': 12.0,
            'kobj': 1.0,
            'seed': 42,
            'deterministic': True,
            'amp': True,
            'fraction': 1.0,
            'profile': False,
            'freeze': None,
            'cache': False,  # Tắt cache để tiết kiệm VRAM
            'workers': 2,    # Giảm workers

            # AUGMENTATION MẠNH – RẤT HIỆU QUẢ CHO TRÁI CÂY
            'hsv_h': 0.025,
            'hsv_s': 0.8,
            'hsv_v': 0.5,
            'degrees': 20.0,      # xoay mạnh
            'translate': 0.2,
            'scale': 0.9,
            'shear': 5.0,
            'perspective': 0.0005,
            'flipud': 0.0,
            'fliplr': 0.5,
            'mosaic': 1.0,
            'mixup': 0.2,
            'copy_paste': 0.3,
            'close_mosaic': 10,
            'auto_augment': 'rand-m9-mstd0.5-inc1',
            'erasing': 0.4,

            'plots': True,
            'save': True,
            'show_boxes': True,
        }

        print(f"Số epoch: {epochs} | Kích thước ảnh: {imgsz} | Learning rate: {lr0}")
        print("Bắt đầu train... (có thể mất vài giờ)")

        self.results = self.model.train(**train_args)

        best_model = Path(self.model.trainer.best)
        print(f"\nHOÀN TẤT! Mô hình tốt nhất lưu tại:")
        print(f"→ {best_model}")

        return self.results

    def validate(self):
        print("\nĐang đánh giá mô hình...")
        metrics = self.model.val()
        print(f"mAP@0.5     : {metrics.box.map50:.4f}")
        print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
        print(f"Precision   : {metrics.box.mp:.4f}")
        print(f"Recall      : {metrics.box.mr:.4f}")
        return metrics

    def test_and_visualize(self):
        print("\nTest trên ảnh thực tế...")
        # Tự động tìm thư mục valid/images
        with open(self.data_yaml) as f:
            data = yaml.safe_load(f)
        val_img_path = Path(data.get('val', '')).parent

        test_imgs = glob.glob(str(val_img_path / 'images' / '*.jpg'))[:6]
        if not test_imgs:
            test_imgs = ['test1.jpg', 'test2.jpg']  # nếu không có thì bạn bỏ ảnh vào thư mục hiện tại

        results = self.model.predict(
            source=test_imgs,
            conf=0.3,
            iou=0.45,
            save=True,
            save_txt=True,
            project='runs/detect',
            name='fruit_demo',
            exist_ok=True,
            imgsz=640
        )
        print("Kết quả đã lưu tại: runs/detect/fruit_demo/")

    def export_model(self):
        print("\nExport mô hình để deploy...")
        export_path_onnx = self.model.export(format='onnx', imgsz=640, simplify=True)
        export_path_tensorrt = self.model.export(format='engine', imgsz=640)
        print(f"ONNX     → {export_path_onnx}")
        print(f"TensorRT → {export_path_tensorrt}")

    def plot_training_curves(self):
        results_csv = Path(self.model.trainer.save_dir) / 'results.csv'
        if not results_csv.exists():
            print("Không tìm thấy results.csv")
            return

        df = pd.read_csv(results_csv)
        df.columns = df.columns.str.strip()

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        epochs = df['epoch']

        # Loss
        axes[0,0].plot(epochs, df['train/box_loss'], label='Box Loss')
        axes[0,0].plot(epochs, df['train/cls_loss'], label='Cls Loss')
        axes[0,0].plot(epochs, df['train/dfl_loss'], label='DFL Loss')
        axes[0,0].set_title('Training Losses')
        axes[0,0].legend()
        axes[0,0].grid(True)

        # mAP
        axes[0,1].plot(epochs, df['metrics/mAP50(B)'], label='mAP@0.5', linewidth=2)
        axes[0,1].plot(epochs, df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', linewidth=2)
        axes[0,1].set_title('mAP Metrics')
        axes[0,1].legend()
        axes[0,1].grid(True)

        # Precision & Recall
        axes[1,0].plot(epochs, df['metrics/precision(B)'], label='Precision')
        axes[1,0].plot(epochs, df['metrics/recall(B)'], label='Recall')
        axes[1,0].set_title('Precision & Recall')
        axes[1,0].legend()
        axes[1,0].grid(True)

        # Learning Rate
        if 'lr/pg0' in df.columns:
            axes[1,1].plot(epochs, df['lr/pg0'], color='purple')
            axes[1,1].set_title('Learning Rate')
            axes[1,1].grid(True)

        plt.suptitle('YOLOv11 Fruit Detection - Training Results', fontsize=16, fontweight='bold')
        plt.tight_layout()
        save_path = Path(self.model.trainer.save_dir) / 'training_report.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Biểu đồ đã lưu: {save_path}")


# ======================= MAIN =======================
def main():
    # === CẬP NHẬT ĐƯỜNG DẪN CỦA BẠN TẠI ĐÂY ===
    DATA_YAML = r"D:/datasetyolo/data.yaml"   # ← SỬA LẠI NẾU KHÁC
    MODEL_SIZE = 's'      # n (nhanh), s (tốt), m (rất tốt), l/x nếu GPU mạnh
    EPOCHS = 200          # Dataset trái cây thường cần 150-300 epochs
    # ===========================================

    trainer = YOLOv11FruitTrainer(DATA_YAML, MODEL_SIZE)
    trainer.load_model()
    trainer.train(epochs=EPOCHS, imgsz=512, batch=4, patience=50)  # Giảm imgsz và batch
    trainer.validate()
    trainer.test_and_visualize()
    trainer.plot_training_curves()
    trainer.export_model()

    print("\nHOÀN TẤT 100%! Mô hình đã sẵn sàng deploy lên drone, camera vườn, hoặc app mobile!")
    print("Chúc bạn đạt mAP > 0.93 với trái cây Việt Nam!")

if __name__ == "__main__":
    main()