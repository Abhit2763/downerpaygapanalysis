# Downer Pay Gap Analysis

Machine learning analysis of the WGEA Employer Gender Pay Gaps dataset (2024-25), completed for RMIT's Case Studies in Data Science, Individual Task 1 (Part 1.3: Data Analysis).

## Context
This code supports the data science role analysis for a Reporting & Data Analyst position at Downer Group (Energy & Utilities, People & Culture team).

## Data Source
WGEA Employer Gender Pay Gaps Spreadsheet (2024-25), publicly available at:
https://www.wgea.gov.au/publications/employer-gender-pay-gaps-report

## Task
Binary classification: predicting whether an employer's average total remuneration gender pay gap falls within the target range (-5% to +5%) based on sector, industry, employer size, and workforce gender composition by pay quartile.

## Models
- Support Vector Machine (SVM)
- Neural Network (Multi-layer Perceptron / MLP)

## Files
- `01_data_prep.py` — loads and cleans the WGEA data, encodes features, saves prepared data
- `02_train_models.py` — trains both models, generates evaluation metrics (accuracy, precision, recall, F1, ROC-AUC) and visualisations

## How to Run
1. Download the WGEA spreadsheet from the link above and place it in the same folder as these scripts
2. Install dependencies: `pip3 install pandas scikit-learn matplotlib seaborn openpyxl`
3. Run in order:
```
   python3 01_data_prep.py
   python3 02_train_models.py
```
