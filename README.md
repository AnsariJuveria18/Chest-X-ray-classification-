Pneumonia Detection using Chest X-rays

This project implements a deep learning model for detecting Pneumonia from chest X-ray images.  
It uses VGG16 (transfer learning) as the base model, combined with additional dense layers for classification.

The model is trained on the Chest X-ray dataset (NORMAL vs PNEUMONIA classes).

---

Dataset
The dataset should follow this folder structure:

chest\_xray/
│── train/
│   ├── NORMAL/
│   ├── PNEUMONIA/
│── val/
│   ├── NORMAL/
│   ├── PNEUMONIA/
│── test/
│   ├── NORMAL/
│   ├── PNEUMONIA/



The dataset is publicly available at [Kaggle - Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia).

---

Model
• Base Model: **VGG16 (pretrained on ImageNet, frozen layers)**
• Added Layers:
  • Flatten
  • Dense (128, ReLU)
  • Dropout (0.5)
  • Dense (1, Sigmoid)

Loss: binary_crossentropy
Optimizer: adam
Metrics: accuracy

---

Training

model.fit(train_generator,
          validation_data=validation_generator,
          epochs=10)


---

Evaluation

• Accuracy and loss on **test set**
• Confusion Matrix
• Classification Report

Example confusion matrix plot:

Predicted → NORMAL | PNEUMONIA
Actual ↓
NORMAL       TN    FP
PNEUMONIA    FN    TP


---

Prediction on New Image
predict_image("chest_xray/test/PNEUMONIA/person1_virus_6.jpeg")


Output:
Prediction: PNEUMONIA (0.95)


---

Results

• Achieved high accuracy in distinguishing **Normal vs Pneumonia** cases.
• Visualized results with confusion matrix and classification report.