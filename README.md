# Plant Disease Detection

A web app that predicts plant disease from a leaf photo and shows where the model looked (Grad-CAM).

## Features
- 38 classes of healthy and diseased leaves
- Confidence score, with a warning below 60%
- Grad-CAM heatmap

## Tech Stack
Python, PyTorch (MobileNetV2, transfer learning), Streamlit, Google Colab

## Dataset
PlantVillage (color images), split 70% train, 15% validation, 15% test.

## Results
- Validation accuracy: 98.9%
- Test accuracy: about 99% (8,146 images)

## Run Locally
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
- Most training photos have plain backgrounds, so real field photos may be misclassified.
- A random split may place photos of the same leaf in both training and testing, which can raise the score.
- It only knows the classes it was trained on.
- It is not a substitute for advice from an agriculture expert.

## Author
Santanu Mondal
