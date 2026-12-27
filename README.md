# Telecom Customer Churn Prediction Using Machine Learning

This project explores whether customer attributes can help predict telecom churn. The notebook follows the work from data inspection and cleaning through exploratory analysis, model comparison and evaluation.

## Project at a glance

**Task:** Binary classification of customer churn (No/Yes). **Notebook:** [Telco_Churn_Final.ipynb](Telco_Churn_Final.ipynb).

**Context:** Second-semester machine-learning project. The notebook is the complete record of the code, saved outputs and analysis.

## Data and preparation

The notebook inspects a telecom customer dataset with 7,043 rows and 21 columns. The target, Churn, is mapped from No/Yes to 0/1. Customer attributes include tenure and charges.

The preparation removes customerID, converts TotalCharges to numeric and fills its missing values with the median. Categorical values are one-hot encoded and features are scaled for modelling. The data is split into training and test sets (80/20), stratified by churn.

## Workflow

Customer data → inspection and cleaning → exploratory plots → feature preparation and stratified train/test split → model comparison → evaluation

## Selected exploratory findings

### Churn distribution

![Churn distribution](churn-distribution.png)

The non-churn class is much larger than the churn class. This imbalance makes accuracy alone insufficient: precision, recall, F1 and ROC-AUC provide additional perspectives on performance for the churn class.

### Tenure and churn

![Tenure by churn class](tenure-vs-churn.png)

Customers who churned tended to have shorter tenure: the median is about 10 months versus about 38 months for non-churners. The distributions overlap, so tenure is informative but not a stand-alone rule or proof of causation.

## Model comparison

The notebook compares tuned logistic regression, a decision tree, random forest, gradient boosting and extra trees. It reports test accuracy, precision, recall, F1 and ROC-AUC, alongside cross-validation ROC-AUC.

![Performance comparison across models](model-comparison.png)

The saved comparison shows similar accuracy across models (roughly 0.77–0.80), while recall is lower than accuracy. Tuned logistic regression leads the saved table by test accuracy; a model can still miss many actual churners even when its accuracy looks strong.

### Tuned logistic regression: saved notebook results

| Test accuracy | Precision | Recall | F1 | Test ROC-AUC | CV ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| 0.8013 | 0.6478 | 0.5508 | 0.5954 | 0.8408 | 0.8459 |

These are results from the notebook's held-out split, not a deployed system or evidence of business impact. The model ranking uses test accuracy, so an independent validation set would be needed for a less biased final assessment.

Precision of 0.6478 means roughly 65% of predicted churners were actual churners; recall of 0.5508 means roughly 55% of actual churners were identified on this test split.

## Limitations and next steps

The notebook's confusion-matrix and ROC cells reuse prediction variables from the comparison loop. Recompute predictions for the selected estimator before interpreting those plots as its diagnostics. Future work could fit preprocessing within training folds, tune the decision threshold and evaluate on independent data.

## Explore and reproduce

Open the linked notebook to inspect all code and saved outputs. To rerun it, open it in Google Colab or Jupyter, provide the Telco customer churn dataset expected by the loading cell, and run the cells in sequence. The dataset itself is not included in this repository.

**Tools:** Python, pandas, Matplotlib, Seaborn and scikit-learn. The notebook contains the detailed implementation and plots; the PNG files in this repository are selected saved outputs.


**Code:** [Python export of the notebook](telco_churn_final.py). The loading cell expects `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the working directory. NumPy is also used.
