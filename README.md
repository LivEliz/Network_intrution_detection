# Network Intrusion Detection System using Machine Learning

## Project Overview
This project implements a machine-learning-based Network Intrusion Detection System (IDS) using the NSL-KDD dataset. The system classifies network traffic as normal or malicious to help identify potential cyber attacks.

## Dataset
- NSL-KDD dataset
- Contains labeled network connection records
- Binary classification: Normal (0) vs Attack (1)

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- Logistic Regression
- Random Forest Classifier

## Methodology
1. Loaded and structured the NSL-KDD dataset
2. Converted multi-class attack labels into binary labels
3. Applied one-hot encoding to categorical features
4. Performed train-test split with stratification
5. Standardized features using StandardScaler
6. Trained and evaluated Logistic Regression and Random Forest models
7. Saved the best-performing model for reuse

## Results
- Logistic Regression achieved strong baseline performance
- Random Forest achieved very high accuracy and recall for attack detection
- Confusion matrix and classification report used for evaluation

## How to Run
```bash
python intrusion_detection.py
