# inference.py
import cv2
import numpy as np
from mtcnn import MTCNN
from tensorflow.keras.models import load_model

detector = MTCNN()
model = load_model("clahe_age_gender.keras")

def detect_and_predict(image_bgr):
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    detections = detector.detect_faces(img_rgb)
    
    if len(detections) == 0:
        return image_bgr, []

    results = []
    for i, d in enumerate(detections):
        x, y, w, h = d['box']
        x, y = max(0, x), max(0, y)
        face = img_rgb[y:y+h, x:x+w]
        
        if face.size == 0:
            continue
            
        face_resized = cv2.resize(face, (96, 96))
        face_input = face_resized.astype("float32") / 255.0
        g_pred, a_pred = model.predict(face_input.reshape(1, 96, 96, 3))
        
        # Process predictions
        gender_prob = float(g_pred[0][0])
        gender_label = "Female" if gender_prob > 0.5 else "Male"
        age_pred = int(round(a_pred[0][0]))
        
        # Calculate confidence (distance from 0.5 threshold)
        gender_confidence = abs(gender_prob - 0.5) * 2  # Scale to 0-1
        
        # Annotate the image
        cv2.rectangle(image_bgr, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(image_bgr, f"Person {i+1}", (x, y-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(image_bgr, f"{gender_label}, {age_pred} yrs", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        # Store results in format expected by Streamlit app
        results.append({
            "person_id": i + 1,
            "age": age_pred,
            "gender": gender_label,
            "confidence": gender_confidence,
            "gender_prob": gender_prob,
            "box": (x, y, w, h),
            "detection_confidence": d.get('confidence', 0.0)  # MTCNN face detection confidence
        })

    return image_bgr, results