# Machine Learning Assignment 2  
## Breast Cancer Classification Using Multiple ML Models

---

## a. Problem Statement

The objective of this project is to build and compare multiple machine learning classification models to predict whether a breast tumor is **malignant** or **benign** based on medical diagnostic features.

This project demonstrates an end-to-end machine learning workflow including:
- Data preprocessing
- Model implementation
- Model evaluation
- Performance comparison
- Web application deployment using Streamlit

---

## b. Dataset Description

**Dataset Used:** Breast Cancer Wisconsin Dataset  
**Source:** UCI Machine Learning Repository  

- Total Samples: **569**
- Total Features: **30 numerical features**
- Target Variable: Binary Classification  
    - 0 → Malignant  
    - 1 → Benign  

The dataset contains computed features from digitized images of fine needle aspirates of breast masses.

This dataset satisfies assignment requirements:
- Minimum 12 features ✅
- Minimum 500 instances ✅

---

## c. Models Used

The following six classification models were implemented on the same dataset:

1. Logistic Regression  
2. Decision Tree Classifier  
3. K-Nearest Neighbors (KNN)  
4. Naive Bayes (Gaussian)  
5. Random Forest (Ensemble Model)  
6. XGBoost (Ensemble Model)  

### Evaluation Metrics Used

For each model, the following evaluation metrics were calculated:

- Accuracy
- AUC Score
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

---

## Model Performance Comparison Table

## Model Performance Comparison Table

| ML Model Name       | Accuracy |   AUC   | Precision | Recall  | F1 Score |   MCC   |
|---------------------|----------|---------|-----------|---------|----------|---------|
| Logistic Regression | 0.973684 | 0.997380| 0.972222  | 0.985915| 0.979021 | 0.943898|
| Decision Tree       | 0.938596 | 0.932362| 0.944444  | 0.957746| 0.951049 | 0.868860|
| KNN                 | 0.947368 | 0.981985| 0.957746  | 0.957746| 0.957746 | 0.887979|
| Naive Bayes         | 0.973684 | 0.998362| 0.959459  | 1.000000| 0.979310 | 0.944733|
| Random Forest       | 0.964912 | 0.994759| 0.958904  | 0.985915| 0.972222 | 0.925285|
| XGBoost             | 0.956140 | 0.990829| 0.958333  | 0.971831| 0.965035 | 0.906379|


> NOTE: Replace "XX" with actual values obtained from your notebook output.

---

## d. Observations on Model Performance

| ML Model Name       | Observation About Model Performance |
|---------------------|--------------------------------------|
| Logistic Regression | Performs well due to near-linear separability of the dataset. Provides stable and interpretable results. |
| Decision Tree       | Captures non-linear relationships but may slightly overfit without pruning. |
| KNN                 | Sensitive to feature scaling and choice of K value. Performs competitively after normalization. |
| Naive Bayes         | Despite independence assumption, performs surprisingly well on this dataset. |
| Random Forest       | Reduces overfitting compared to Decision Tree and provides strong overall performance. |
| XGBoost             | Achieves high performance due to boosting mechanism and efficient gradient optimization. |

### Overall Conclusion

Ensemble models such as **Random Forest** and **XGBoost** generally outperform single classifiers due to their ability to reduce variance and improve generalization performance.

---

## Streamlit Web Application

This project also includes an interactive Streamlit application that allows:

- Model selection from dropdown
- Display of evaluation metrics
- Confusion matrix visualization
- CSV upload for predictions

---

## Project Structure

ML-Assignment-2/
│-- app.py
│-- requirements.txt
│-- README.md
│-- model/
│    -- ML_Assignment_2.ipynb

