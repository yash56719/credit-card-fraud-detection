# credit-card-fraud-detection
A Machine Learning-based Credit Card Fraud Detection system developed using Python. This project uses Logistic Regression, Decision Tree, and Random Forest algorithms to identify potentially fraudulent transactions. It also includes a Streamlit dashboard for CSV uploads, fraud predictions, transaction analysis, and downloadable results.

# Credit Card Fraud Detection Using Machine Learning

## Project Overview
This project focuses on detecting potentially fraudulent credit card transactions using Machine Learning techniques. The system analyses transaction data and predicts whether a transaction is genuine or potentially fraudulent.

## What We Have Done
1. **Dataset Collection:** Used the Credit Card Fraud Detection dataset from Kaggle, containing 284,807 transactions and 31 columns.
2. **Exploratory Data Analysis (EDA):** Analysed the dataset by checking missing values, duplicate records, transaction amounts, class distribution, and feature correlations.
3. **Data Preprocessing:** Separated input features and target labels, divided the dataset into 80% training and 20% testing data, and applied feature scaling.
4. **Handling Imbalanced Data:** Used SMOTE (Synthetic Minority Over-sampling Technique) on the training data to balance genuine and fraudulent transactions.
5. **Model Implementation:** Trained and compared three Machine Learning algorithms:
   - Logistic Regression
   - Decision Tree
   - Random Forest
6. **Model Evaluation:** Evaluated the models using accuracy, precision, recall, F1-score, and confusion matrices.
7. **Streamlit Dashboard:** Developed an interactive web application where users can upload transaction CSV files, view fraud predictions, analyse results, and download the prediction report.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Joblib
- Streamlit
- Google Colab and VS Code

## Dataset Information
The dataset contains 284,807 transactions:
- Genuine transactions: 284,315
- Fraudulent transactions: 492
- Total columns: 31

The target column is `Class`, where:
- `0` = Genuine transaction
- `1` = Fraudulent transaction

## Project Outcome
The project demonstrates how Machine Learning can be used to identify potentially fraudulent credit card transactions. The Streamlit dashboard makes the trained model accessible through a simple interface and allows users to analyse transaction data without running the training code.

**Note:** Predictions indicate potentially fraudulent transactions and should not be treated as confirmed fraud.
