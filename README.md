# Predictive Credit Risk Modeling: Classification Pipeline

## Project Overview
This project develops a logistic regression framework to identify potential loan defaults. By transforming raw borrower data into a predictive classification model, this analysis evaluates credit risk at scale. The model focuses on reconciling the statistical challenges of class imbalance, where the significant discrepancy between performing and non-performing loans threatens to bias the model toward "No Default" predictions.

## Technical Methodology
1. **Feature Engineering:** Five primary borrower attributes are selected to act as independent variables, while `loan_status` serves as the binary dependent variable.
2. **Predictive Modeling:** A logistic regression classifier is trained to estimate the probability of default based on identified feature thresholds.
3. **Evaluation Framework:** Model quality is measured using a multi-metric dashboard:
   - **Accuracy:** The baseline success rate of classification.
   - **ROC-AUC:** The model's ability to discriminate between default and non-default categories.
   - **Recall:** Specifically monitored to measure the model’s efficacy in identifying true defaulters versus "false negatives."

## Classification Performance
| Metric | Result |
| :--- | :---: |
| **Overall Accuracy** | 83.24% |
| **ROC-AUC Score** | 0.84 |
| **Recall (Defaulters)** | 40.0% |

## Strategic Analysis & Model Refinement

### 1. The Class Imbalance Challenge
The dataset exhibits significant class imbalance. The model displays a clear bias toward predicting the majority class (fully paid loans), which inflates overall accuracy but leads to the misclassification of 1,109 out of 1,861 actual default cases.

### 2. Risk Mitigation & Model Tuning
To bridge the gap between simple classification and real-world lending utility, the model requires a higher sensitivity toward default detection. I have implemented a weighting strategy—specifically, applying `class_weight='balanced'`—to penalize misclassified defaults more heavily than performing loans. This trade-off decreases raw overall accuracy in exchange for a substantial increase in the recall of defaulters.



## Technical Environment
* **Language:** Python
* **Modeling Engine:** `scikit-learn` (Logistic Regression)
* **Data Exploration:** `pandas` & `seaborn`
* **Performance Metrics:** `roc_auc_score`, `classification_report`, `confusion_matrix`
