import cv2
from ultralytics import YOLO
import numpy as np

# Load trained model
model = YOLO('runs/detect/fruit_yolov11_final/weights/best.pt')

def draw_detection_frame(frame, x, y, w, h):
    """Vẽ khung nhận diện"""
    # Khung chính
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Các góc
    corner_len = 25
    cv2.line(frame, (x, y), (x + corner_len, y), (0, 255, 255), 4)
    cv2.line(frame, (x, y), (x, y + corner_len), (0, 255, 255), 4)
    cv2.line(frame, (x + w, y), (x + w - corner_len, y), (0, 255, 255), 4)
    cv2.line(frame, (x + w, y), (x + w, y + corner_len), (0, 255, 255), 4)
    cv2.line(frame, (x, y + h), (x + corner_len, y + h), (0, 255, 255), 4)
    cv2.line(frame, (x, y + h), (x, y + h - corner_len), (0, 255, 255), 4)
    cv2.line(frame, (x + w, y + h), (x + w - corner_len, y + h), (0, 255, 255), 4)
    cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_len), (0, 255, 255), 4)
    
    # Text hướng dẫn
    cv2.putText(frame, "Dat trai cay vao day", (x, y - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

def main():
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Không thể mở camera!")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Khung nhận diện ở giữa
    frame_w, frame_h = 250, 250
    frame_x = (640 - frame_w) // 2
    frame_y = (480 - frame_h) // 2
    
    print("🍎 YOLO Fruit Detection với khung nhận diện")
    print("📹 Nhấn 'q' để thoát, 's' để chụp ảnh")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Không đọc được frame từ camera!")
            break
        
        # Flip frame horizontally (mirror effect)
        frame = cv2.flip(frame, 1)
        
        # Vẽ khung nhận diện
        draw_detection_frame(frame, frame_x, frame_y, frame_w, frame_h)
        
        # Run YOLO detection
        results = model(frame, conf=0.5, verbose=False)
        
        # Draw results on frame
        annotated_frame = results[0].plot()
        
        # Vẽ lại khung sau khi plot (để không bị đè)
        draw_detection_frame(annotated_frame, frame_x, frame_y, frame_w, frame_h)
        
        # Add info text
        cv2.putText(annotated_frame, f"Frame: {frame_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, "Press 'q' to quit, 's' to save", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show frame
        cv2.imshow("🍎 YOLO Fruit Detection", annotated_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"detected_fruit_{frame_count}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"💾 Đã lưu: {filename}")
        
        frame_count += 1
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("🔚 Chương trình đã kết thúc!")

if __name__ == "__main__":
    main()
