# Bankruptcy Prediction

A machine learning project that predicts whether a company is likely to go bankrupt using financial statement ratios from Taiwanese companies. The project covers the complete machine learning workflow, including exploratory data analysis (EDA), data cleaning, feature engineering, model training, hyperparameter tuning, and model evaluation.

---

## Problem Statement

Predict whether a company will go bankrupt based on **95 financial indicators** extracted from accounting statements.

Since the dataset is highly imbalanced, the project focuses on evaluation metrics such as **Precision**, **Recall**, and **F1-score** rather than Accuracy alone.

---

## Dataset

**Source:** Taiwan Economic Journal (TEJ), available through OpenML.

* **Samples:** 6,819 companies
* **Features:** 95 numerical financial ratios
* **Target:**

  * `0` = Healthy
  * `1` = Bankrupt

The financial ratios include:

* Profitability
* Liquidity
* Leverage
* Cash flow
* Operating efficiency
* Growth indicators

---

## Project Structure

```
Bankruptcy-Prediction/
│
├── 01_eda.ipynb
├── 02_data_cleaning.ipynb
├── 03_model_building.ipynb
├── utils.py
├── requirements.txt
├── README.md
│
└── data/
    ├── bankruptcy.csv
    └── bankruptcy_cleaned.csv
```

---

## Exploratory Data Analysis

The EDA notebook includes:

* Dataset overview
* Missing value inspection
* Class imbalance analysis
* Distribution of numerical features
* Correlation analysis
* Feature visualization using histograms and boxplots

---

## Data Cleaning & Feature Engineering

The preprocessing stage includes:

* Outlier capping (Winsorization)
* Feature engineering

  * Average Profitability
  * Average Leverage
  * Average Liquidity
* Data preparation for model training

---

## Models Evaluated

* Random Forest
* Tuned Random Forest (GridSearchCV)
* Decision Tree
* Logistic Regression
* Support Vector Machine (SVM)
* K-Nearest Neighbors (KNN)
* Gradient Boosting
* Gaussian Naive Bayes

---

## Results

| Model                     |   Accuracy |  Precision |     Recall |   F1 Score |
| ------------------------- | ---------: | ---------: | ---------: | ---------: |
| **Random Forest (Tuned)** | **96.33%** | **45.59%** | **70.45%** | **55.36%** |
| Decision Tree             |     96.26% |     41.03% |     36.36% |     38.55% |
| Gradient Boosting         |     96.92% |     54.17% |     29.55% |     38.24% |
| Logistic Regression       |     96.77% |     50.00% |     27.27% |     35.29% |
| KNN                       |     96.85% |     52.38% |     25.00% |     33.85% |
| Random Forest             | **97.21%** |     75.00% |     20.45% |     32.14% |
| Gaussian Naive Bayes      |     87.24% |     17.82% | **81.82%** |     29.27% |
| SVM                       |     90.76% |     19.40% |     59.09% |     29.21% |

---

## Key Findings

* The dataset is highly imbalanced (approximately **30:1** healthy-to-bankrupt companies).
* Accuracy alone is misleading for this problem.
* The **Tuned Random Forest** achieved the best overall balance between Precision and Recall, producing the highest **F1-score (55.36%)**.
* The standard Random Forest achieved the highest Accuracy but failed to identify many bankrupt companies.
* Tree-based ensemble models outperformed linear models on this dataset.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook

---

## How to Run

1. Clone the repository

```bash
git clone https://github.com/AlaaAbdelsabour/Bankruptcy-Prediction.git
```

2. Install the required packages

```bash
pip install -r requirements.txt
```

3. Launch Jupyter Notebook

```bash
jupyter notebook
```

4. Run the notebooks in order:

* `01_eda.ipynb`
* `02_data_cleaning.ipynb`
* `03_model_building.ipynb`

---

## Future Improvements

* Apply SMOTE or other resampling techniques.
* Experiment with XGBoost, LightGBM, and CatBoost.
* Perform additional hyperparameter tuning.
* Explore more advanced financial feature engineering.
* Evaluate models using ROC-AUC and Precision-Recall curves.
