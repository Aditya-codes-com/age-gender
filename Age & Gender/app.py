# app.py
import streamlit as st
from PIL import Image
import numpy as np
import cv2
from inference import detect_and_predict
import io

st.title("Age & Gender Predictor")

uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
if uploaded:
    # read into OpenCV
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    out_img, results = detect_and_predict(img.copy())
    
    # Display the image
    st.image(cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB), caption="Processed Image", use_column_width=True)
    
    # Display results outside the image
    st.subheader("Detection Results")
    
    if results:
        for i, result in enumerate(results):
            st.write(f"**Person {i+1}:**")
            # Create columns for better formatting
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"Age: {result.get('age', 'Unknown')}")
            with col2:
                st.write(f"Gender: {result.get('gender', 'Unknown')}")
            
            # Add confidence scores if available
            if 'confidence' in result:
                st.write(f"Confidence: {result['confidence']:.2f}")
            st.write("---")  # Separator line
    else:
        st.write("No faces detected in the image.")
        
    # Show raw results for debugging (optional)
    with st.expander("Raw Detection Data"):
        st.json(results)