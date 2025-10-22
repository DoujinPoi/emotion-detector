import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model
import os

# Load the model
#model = load_model('../model/best_emotion_model_resumed.h5')
model_path = os.path.join(os.path.dirname(__file__), '../model/best_emotion_model_resumed.h5')
print(f"📂 Loading model from: {os.path.abspath(model_path)}")
model = load_model(model_path)
print("✅ Model loaded successfully.")

# FER2013 emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Emotion based colors
emotion_colors = {
    'Angry': (0, 0, 255),        # Red
    'Disgust': (0, 100, 0),      # Dark green
    'Fear': (128, 0, 128),       # Purple
    'Happy': (0, 255, 255),      # Yellow
    'Sad': (255, 0, 0),          # Blue
    'Surprise': (255, 255, 0),   # Cyan
    'Neutral': (0, 255, 0)       # Green
}

# Load the face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
print("🎬 Webcam started — press 'q' to quit.")

prev_emotion = ""
stable_emotion = ""
confidence_buffer = []
prev_time = time.time()
fps = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi = roi_gray.astype('float') / 255.0
        roi = np.expand_dims(roi, axis=(0, -1))

        preds = model.predict(roi, verbose=0)[0]
        emotion = emotion_labels[np.argmax(preds)]
        confidence = np.max(preds)

        # Smooth emotion output (reduce flicker)
        if emotion == prev_emotion:
            confidence_buffer.append(confidence)
        else:
            confidence_buffer = [confidence]
        prev_emotion = emotion

        # Average confidence for stability
        avg_conf = np.mean(confidence_buffer)
        if len(confidence_buffer) > 3:
            stable_emotion = emotion

        color = emotion_colors.get(stable_emotion or emotion, (0, 255, 0))

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        label_text = f"{stable_emotion or emotion} ({avg_conf*100:.1f}%)"
        cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Show FPS counter
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.imshow("Emotion Detection (Pro)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("🛑 Webcam stopped.")
