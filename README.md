# 🔥 Wildfire Detection using DenseNet with Advanced Image Preprocessing

## Overview
This project presents a deep learning–based wildfire detection system that integrates
advanced image preprocessing techniques with a DenseNet121 architecture to improve
detection accuracy under challenging visual conditions such as smoke, haze, and low illumination.

## Key Contributions
- Implemented Multi-Scale Retinex (MSR) for illumination normalization
- Applied RGB → YCbCr color space transformation to enhance fire-related features
- Designed and optimized a DenseNet121-based CNN
- Achieved **98.84% classification accuracy**, outperforming baseline CNNs by 8–16%

## Dataset
- Wildfire Dataset (2,700+ high-resolution images)
- Classes: Fire / No-Fire
- Source: Publicly available wildfire imagery (Kaggle)

> Dataset is not included in this repository due to size constraints.

## Methodology
1. Exploratory Data Analysis (EDA)
2. Image preprocessing:
   - RGB to YCbCr conversion
   - Multi-Scale Retinex (MSR)
3. Model training using DenseNet121
4. Hyperparameter tuning
5. Model evaluation

## Model Architecture
- Backbone: DenseNet121 (Transfer Learning)
- Optimizer: Adam
- Loss: Binary Cross-Entropy

## Results
| Model | Accuracy |
|------|----------|
| CNN (No Preprocessing) | 82.89% |
| CNN (With Preprocessing) | 92.11% |
| DenseNet (No Preprocessing) | 90.95% |
| **DenseNet + MSR + YCbCr** | **98.84%** |

## Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- Scikit-learn
- Matplotlib & Seaborn

## Future Work
- Real-time wildfire detection
- UAV / drone integration
- Edge deployment optimization

## Trained Models
Due to size constraints, trained models are not included in this repository.
Pretrained weights can be provided upon request.


## Dataset

This project uses the Wildfire Dataset (2N Version), consisting of over 10GB of
high-resolution images split into train, validation, and test sets.

Due to size constraints, the dataset is not included in this repository.

Dataset structure expected:

data/
└── the_wildfire_dataset_2n_version/
    ├── train/
    ├── val/
    └── test/


## Sample Dataset Included

A small sample dataset (10 images per class per split) is included
for demonstration and inference testing purposes only.

Full training was performed on the complete Wildfire Dataset (2N Version),
which is not included due to size constraints.

