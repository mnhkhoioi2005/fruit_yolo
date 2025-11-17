import cv2
from ultralytics import YOLO
import time
from collections import Counter

# Load trained model
model = YOLO('runs/detect/fruit_yolov11_final/weights/best.pt')

def main():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Không thể mở camera!")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("🍎 Advanced YOLO Fruit Detection")
    print("Controls: 'q'=quit, 's'=save, 'r'=reset stats")
    
    # Statistics
    detection_history = []
    start_time = time.time()
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # YOLO detection
        results = model(frame, conf=0.4, verbose=False)
        annotated_frame = results[0].plot()
        
        # Extract detections
        detections = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]
                detections.append(class_name)
        
        detection_history.extend(detections)
        
        # Calculate FPS
        fps = frame_count / (time.time() - start_time) if frame_count > 0 else 0
        
        # Draw statistics
        y_offset = 30
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        y_offset += 25
        cv2.putText(annotated_frame, f"Detections: {len(detections)}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Show top detected fruits
        if detection_history:
            fruit_counts = Counter(detection_history[-100:])  # Last 100 detections
            top_fruits = fruit_counts.most_common(3)
            
            y_offset += 30
            cv2.putText(annotated_frame, "Top Fruits:", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            for i, (fruit, count) in enumerate(top_fruits):
                y_offset += 20
                text = f"{i+1}. {fruit}: {count}"
                cv2.putText(annotated_frame, text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        cv2.imshow("🍎 Advanced Fruit Detection", annotated_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"fruit_detection_{int(time.time())}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"💾 Saved: {filename}")
        elif key == ord('r'):
            detection_history.clear()
            start_time = time.time()
            frame_count = 0
            print("🔄 Statistics reset!")
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Final statistics
    if detection_history:
        total_detections = len(detection_history)
        unique_fruits = len(set(detection_history))
        print(f"\n📊 Final Statistics:")
        print(f"Total detections: {total_detections}")
        print(f"Unique fruits detected: {unique_fruits}")
        print(f"Most detected: {Counter(detection_history).most_common(1)[0]}")

if __name__ == "__main__":
    main()
