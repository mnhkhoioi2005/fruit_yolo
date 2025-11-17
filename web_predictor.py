import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('models/fruit_model_full.h5')

@st.cache_data
def load_classes():
    with open('fruit_classes.txt', 'r') as f:
        return [line.strip().split(': ')[1] for line in f.readlines()]

def predict_fruit(image, model, classes):
    img = image.resize((100, 100))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]
    
    return classes[predicted_class], confidence

st.title("🍎 Nhận Diện Trái Cây")
st.write("Upload hình ảnh để nhận diện loại trái cây")

uploaded_file = st.file_uploader("Chọn hình ảnh...", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption='Hình ảnh đã upload', use_column_width=True)
    
    with col2:
        with st.spinner('Đang nhận diện...'):
            model = load_model()
            classes = load_classes()
            fruit_name, confidence = predict_fruit(image, model, classes)
            
            st.success(f"**Trái cây:** {fruit_name}")
            st.info(f"**Độ tin cậy:** {confidence:.2%}")
            
            if confidence > 0.8:
                st.balloons()
