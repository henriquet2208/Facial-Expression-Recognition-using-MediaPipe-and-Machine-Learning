# 😊 IAAPLI Project - Facial Expression Recognition using MediaPipe and Machine Learning

## 📘 Overview
This project implements a **facial expression recognition system** that detects facial landmarks using **Google MediaPipe** and classifies whether a person is **smiling or not smiling** using a set of **machine learning models**.

It combines **computer vision** and **machine learning** techniques to extract meaningful facial geometry data and use it for emotion classification.  
The full project was developed for the **Artificial Intelligence Applied (IAAPLI)** course at the **Instituto Superior de Engenharia do Porto (ISEP)**.

---

## 👥 Authors
- **Henrique Teixeira - 1200883**
   - *Master’s Degree in Critical Computing Systems Engineering*
   - *Bachelor's Degree in Electrical and Computer Engineering* 

📧 Email: [henriqueteixeira227@gmail.com]  
🔗 LinkedIn: [https://www.linkedin.com/in/henrique-teixeira-032562261](https://www.linkedin.com/in/henrique-teixeira-032562261)


- **Guilherme Zenha - 1201398** 
   - *Bachelor's Degree in Electrical and Computer Engineering* 

---

## 📦 Dataset

The dataset used is the **Smile Dataset** available on Kaggle:  
🔗 [Smiling & Non-Smiling Dataset](https://www.kaggle.com/datasets/henriqueteixeira22/smile-dataset)

This dataset contains facial images classified into two categories:
- `smile/` — people smiling  
- `no_smile/` — people not smiling 

--- 

## ⚙️ Installation and Setup

### 1️⃣ Requirements
Ensure you have Python **3.8–3.11** installed (MediaPipe is not yet compatible with Python 3.12+).

Install dependencies:
```bash
pip install -r requirements.txt
```

> - ⚠️ Notes: 
   >     - These versions are stable and compatible with Python 3.8–3.11.
   >     - If you’re on Python 3.12 or newer, **mediapipe** may fail to install — downgrade to Python 3.11 for best results.

---

## 🚀 Step 1 — Extract Face Landmarks

Run:
```bash
python getImageData.py
```
### What this script does:
   - Detects 3D facial landmarks using `MediaPipe FaceMesh`.
   - Extracts coordinates from facial contours and lips.
   - Deletes images without detectable faces.
   - Saves all landmark data to `face_landmarks.csv`.
   - Saves annotated versions of each image in `annotated_images/`.
   - Displays a random selection of 9 annotated images. 

---

## 🤖 Step 2 — Train and Evaluate Models

Run:
```bash
python modelo.py
```
### What this script does:
   - Loads and scales the dataset (face_landmarks.csv).
   - Encodes class labels (`smile` / `no_smile`).
   - Trains and evaluates four models:
      - Logistic Regression
      - Random Forest
      - Support Vector Machine (SVM)
      - Multi-Layer Perceptron (MLP Neural Network)
   - Generates and displays:
      - Accuracy comparison bar chart
      - ROC curves (AUC comparison)
      - Confusion matrices for each model
      - MLP training accuracy and loss curves

---

## 📊 Results

The detailed analysis, visualizations, and model comparisons are documented in:
📄 Relatório.pdf

> ⚠️ Note: The report is written in Portuguese, which is the authors’ native language.

It includes:
- Model evaluation using both Weka and Python (scikit-learn)
- Comparison of Logistic Regression, SVM (SMO), Random Forest, and MLP
- Accuracy metrics, ROC curves, and confusion matrices
- Conclusions on model performance and real-world applicability

---

## 🧠 Summary of Findings

- MediaPipe efficiently extracts precise 3D facial landmarks for emotion analysis.
- Machine Learning models like MLP and Random Forest perform best for smile detection.
- The project demonstrates the effectiveness of combining landmark-based features with classical ML algorithms.
- Results align with expectations and validate MediaPipe’s potential for facial expression recognition.
