#!/bin/bash

echo "🍎 Starting YOLO Fruit Detection Camera..."

# Activate virtual environment
if [ -d "fruit_env" ]; then
    source fruit_env/bin/activate
    echo "✅ Activated fruit_env"
elif [ -d "venv" ]; then
    source venv/bin/activate
    echo "✅ Activated venv"
else
    echo "⚠️  No virtual environment found, using system Python"
fi

# Check if model exists
if [ ! -f "runs/detect/fruit_yolov11_final/weights/best.pt" ]; then
    echo "❌ Model not found! Please train the model first."
    exit 1
fi

echo "🚀 Launching camera detection..."
python fruit_camera_yolo.py
