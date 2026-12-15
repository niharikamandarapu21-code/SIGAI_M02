# SIGAI_M02: Hospital Stay and Readmission Prediction

End-to-end supervised learning solution for **ACM SIGAI ML Tasks (Season 2, Task 2)** using the **UCI Diabetes 130-US Hospitals (1999–2008)** dataset (`diabetic_data.csv`).

## Project Overview
- **Regression Target (`time_in_hospital`):** Trained an Ordinary Least Squares **Linear Regression** model using 7 clinical utilization features (`num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`) and evaluated it against a mean-predictor baseline (`MAE = 1.9251`, `MSE = 6.3637`, `RMSE = 2.5226`, `R² = 0.2689` on the held-out test set).
- **Classification Target (`readmitted == '<30'`):** Built a leak-free `StandardScaler` + `LogisticRegression(class_weight="balanced")` pipeline across all 8 features, selected the decision threshold (`0.50`) strictly via 5-fold out-of-fold training cross-validation, and compared against a majority-class baseline (`ROC-AUC = 0.6360`, `Recall = 0.4800`, `Precision = 0.1712`, `F1 = 0.2524`).
- **Diagnostics & Hand Verification:** Includes actual-vs-predicted and residual plots, odds-ratio analysis, manual 5-row MSE verification, manual single-patient sigmoid probability calculation, and written responses to Q1–Q4.

## Repository Structure
- `SIGAI_M02_Solution.ipynb`: Complete Jupyter Notebook containing data exploration, Linear and Logistic Regression models, visualizations, hand calculations, and written answers (Q1–Q4).
- `README.md`: Project overview, methodology, and instructions to reproduce the results.
- `requirements.txt`: Python dependencies required to run the notebook.

## Setup & How to Run
1. Download `diabetic_data.csv` from the [UCI Diabetes 130-US Hospitals dataset](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) and place it in the same directory as `SIGAI_M02_Solution.ipynb`.
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt