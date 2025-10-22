# 🎥 Emotion Detection using Deep Learning

Real-time facial emotion recognition system powered by **TensorFlow**, **Keras**, and **OpenCV**.  
This project detects human emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) from live webcam footage using a CNN model trained on the **FER2013** dataset.

---

## 🖼️ Demo

![Emotion Detection Demo](assets/demo_screenshot.png)
> Might replace this section with Screenshot from webcam and make it into Screenshot such as .png , .jpg or .gif

---

## 📂 Project Structure

emotion-detector/
│
├── model/
│ └── best_emotion_model_resumed.h5 # Trained CNN model
│
├── src/
│ ├── train_model.ipynb # Model training notebook (Google Colab)
│ └── detect_webcam_pro.py # Real-time emotion detection script
│
├── requirements.txt # Dependencies
└── README.md # Project documentation


---

## ⚙️ Setup and Installation

1️⃣ Clone the repository:
```bash
git clone https://github.com/DoujinPoi/emotion-detector.git
cd emotion-detector

pip install -r requirements.txt

python src/detect_webcam_pro.py

🧠 Model Training

The model was trained using the FER2013 dataset through train_model.ipynb.
The training pipeline includes:

Data normalization and preprocessing

CNN architecture with Conv2D, BatchNorm, MaxPooling, Dropout

Early stopping and model checkpoints

Data augmentation for better generalization

Training was performed in Google Colab with GPU acceleration.

📈 Model Performance
Metric	Value
Validation Accuracy	59.6%
Validation Loss	1.06
Dataset	FER2013 (~35,000 labeled face images)

🧰 Tech Stack

Language: Python 3.10

Framework: TensorFlow / Keras

Libraries: OpenCV, NumPy, Matplotlib, scikit-learn

🚀 Features

Real-time emotion recognition via webcam

Emotion smoothing (reduces flickering predictions)

FPS display for performance monitoring

Colored bounding boxes by emotion type

Reproducible training notebook for full transparency

🙏 Credits

Dataset: FER2013 on Kaggle

License: Creative Commons (CC BY 4.0)

🤝 Contributing

Pull requests are welcome!
If you’d like to improve the model, UI, or documentation, feel free to fork and submit a PR.
For major changes, open an issue first to discuss your ideas.

👤 Author

Raghat
💼 GitHub: @DoujinPoi

💬 Final Notes

This project demonstrates the integration of AI (Deep Learning) and Computer Vision in a real time application.
You can extend it with transfer learning (ResNet, MobileNet) or deploy it as a web app using Streamlit or Flask.

---

## 🧠 Download / Run Demo

You can either **run the webcam emotion detection locally** or **train your own model**:

### ▶️ Run Pretrained Model
The pretrained model `best_emotion_model_resumed.h5` is already included in the repository under `/model/`.  
To launch the real-time demo, simply run:


python src/detect_webcam_pro.py

Your webcam will open, and the app will display a live video feed with detected faces and emotions such as:
Happy (82.5%)
Sad (47.1%)
Neutral (60.3%)

Press q to quit the demo.

