# Academic Project Report
## Evaluation Dashboard for Model Cards Using Real Data

### 1. Introduction
Machine learning models should be evaluated using measures that reflect the consequences of their predictions. Accuracy alone can be misleading when the dataset contains a very small minority class. This project develops an interactive dashboard to compare two classification algorithms on credit card fraud data.

### 2. Dataset selection and justification
The Credit Card Fraud Detection dataset is a real-world transaction dataset available through Kaggle. Its target variable is `Class`, where 0 indicates a legitimate transaction and 1 indicates fraud. The dataset is strongly imbalanced: fraudulent transactions form only a small fraction of all records. It is appropriate because fraud detection is a practical classification problem in which missing a fraudulent transaction can have a financial cost.

### 3. Data preparation
The application checks for the target column, verifies the binary class labels, handles missing numeric feature values using training-independent median replacement, and separates features from the target. A stratified train/test split preserves the class ratio in both partitions. The test partition is kept separate from model fitting for evaluation.

### 4. Models and imbalance handling
**Logistic Regression:** A linear classification algorithm. Features are standardized, and `class_weight="balanced"` increases the relative training penalty for errors on the minority class.

**Random Forest:** An ensemble of decision trees. `class_weight="balanced_subsample"` adjusts class weights within each bootstrap sample. It can capture nonlinear relationships and feature interactions.

### 5. Evaluation metrics
- **Precision:** Of the transactions predicted as fraud, the proportion that are actually fraud.
- **Recall:** Of all actual fraud transactions, the proportion detected by the model.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures how well the model ranks positive cases above negative cases across classification thresholds.
- **PR-AUC:** Summarizes the precision-recall trade-off and is useful for rare positive classes.
- **Confusion matrix:** Shows true negatives, false positives, false negatives and true positives.

### 6. Dashboard components
The Streamlit dashboard presents dataset counts and class distribution, a model metrics comparison table, a selectable metric comparison chart, confusion matrix heatmaps for both models, ROC curves, model cards, and downloadable evaluation outputs.

### 7. Model comparison and interpretation
The dashboard calculates all evaluation results from the actual dataset and displays them after execution. The preferred model should not be selected using accuracy alone. In fraud detection, recall is important because false negatives represent missed fraudulent transactions. Precision is also important because false positives can cause legitimate transactions to be flagged and investigated. F1-score provides a balance between precision and recall, while PR-AUC helps assess performance in the presence of a rare positive class.

The dashboard generates a data-driven comparison after training. The final choice should reflect the relative business costs of missed fraud and false alerts. A production threshold may differ from the default classification threshold and should be selected using validation data and business requirements.

### 8. Limitations
The project uses a single dataset and a fixed train/test evaluation. Results may vary with the split, model parameters and decision threshold. Historical patterns may not represent future fraud. The dashboard is an educational demonstration and does not include live transaction processing, deployment monitoring or human review workflows.

## 9. Actual Model Evaluation Results

Both Logistic Regression and Random Forest were trained and evaluated using the Credit Card Fraud Detection dataset. The following results were obtained from the interactive evaluation dashboard.

### 9.1 Performance Comparison

| Evaluation Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Precision | 6.10% | 95.00% |
| Recall | 91.84% | 77.55% |
| F1-score | 11.44% | 85.39% |
| ROC-AUC | 0.9721 | 0.9473 |

### 9.2 Confusion Matrix Results

**Logistic Regression:**
- True Negatives (TN): 55,479
- False Positives (FP): 1,385
- False Negatives (FN): 8
- True Positives (TP): 90

**Random Forest:**
- True Negatives (TN): 56,860
- False Positives (FP): 4
- False Negatives (FN): 22
- True Positives (TP): 76

### 9.3 Result Interpretation

Logistic Regression achieved a higher recall of 91.84%, indicating that it detected a larger proportion of fraudulent transactions. It also achieved a higher ROC-AUC of 0.9721.

Random Forest achieved higher precision of 95% and an F1-score of 85.39%. It also generated considerably fewer false positive predictions.

### 9.4 Model Selection

Based on the results, Random Forest is the stronger balanced choice according to F1-score and precision at the selected classification threshold. However, Logistic Regression is preferable when detecting as many fraudulent transactions as possible is the main priority.

The final model selection depends on business requirements and the relative cost of missed fraud and false alerts.

These results are based on the default classification threshold and may change when the decision threshold is adjusted.

---

## 10. Conclusion

This project successfully demonstrates the evaluation and comparison of two machine learning classification algorithms using a real-world, highly imbalanced Credit Card Fraud Detection dataset.

The interactive dashboard provides a comprehensive comparison using precision, recall, F1-score, ROC-AUC, confusion matrices and ROC curves.

The experimental results demonstrate that different evaluation metrics can favour different classification models. Therefore, accuracy alone is not sufficient for evaluating models on imbalanced datasets.

Overall, this project highlights the importance of proper model evaluation, interactive visualization and data-driven model selection in real-world applications such as financial fraud detection.