# Imbalanced Classification Model Evaluation Dashboard

A Streamlit dashboard that trains and compares two classifiers on the real Credit Card Fraud Detection dataset. It demonstrates evaluation beyond accuracy for highly imbalanced classification.

## Project features

- Real-world credit card transaction dataset (target column: `Class`)
- Logistic Regression and Random Forest classifiers
- Class imbalance handling with `class_weight="balanced"` and `class_weight="balanced_subsample"`
- Stratified train/test split
- Precision, recall, F1-score, ROC-AUC, PR-AUC and accuracy
- Interactive class distribution, metric comparison, confusion matrices and ROC curves
- Model cards, automatic comparison commentary, and downloadable reports

## Dataset

**Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Download the dataset from Kaggle, extract it, and place `creditcard.csv` in the `data/` directory:

```text
model_evaluation_dashboard/
└── data/
    └── creditcard.csv
```

The original dataset contains 284,807 transactions and 492 fraud cases. The dataset is highly imbalanced: approximately 0.172% of transactions are fraudulent. The application displays the counts and percentage from the actual file loaded.

You can alternatively upload the CSV through the dashboard sidebar.

## Setup (Windows PowerShell)

1. Install Python 3.10 or newer.
2. Open PowerShell in this project folder.
3. Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Start the dashboard:

```powershell
streamlit run app.py
```

Streamlit will open the dashboard in your browser. If it does not, open the local URL printed in the terminal (usually `http://localhost:8501`).

## Methodology

1. The `Class` column is the target: 0 = legitimate, 1 = fraud.
2. The data is divided into training and test sets using a stratified split, preserving the class proportions.
3. Logistic Regression is trained in a pipeline with feature standardization and balanced class weights.
4. Random Forest uses balanced subsample class weights.
5. Both models are evaluated on the same untouched test partition.
6. The dashboard calculates precision, recall, F1-score, ROC-AUC and PR-AUC, and visualizes confusion matrices and ROC curves.

### Why not use accuracy alone?

If almost all transactions are legitimate, a model that predicts every transaction as legitimate can have very high accuracy while detecting no fraud. Recall measures the proportion of actual fraud cases found; precision measures how many predicted fraud cases are truly fraud. F1-score balances precision and recall. ROC-AUC measures ranking discrimination across thresholds. PR-AUC is particularly informative when the positive class is rare.

## Project structure

```text
model_evaluation_dashboard/
├── app.py
├── requirements.txt
├── README.md
├── REPORT.md
├── .gitignore
└── data/
    └── .gitkeep
```

## Important notes

- The dataset is not bundled because it is large and is distributed under the dataset provider's terms. Download it from the source above.
- Do not commit the dataset to a public repository unless you have checked the dataset's current license and sharing terms.
- Results are computed at runtime and depend on the selected test split and Random Forest tree count. Do not copy example numbers from elsewhere.
- This is an educational prototype, not a production fraud detection system. A production system requires threshold selection based on business costs, monitoring, drift checks, privacy/security review and human escalation.

## Evaluation criteria mapping

| Assignment requirement | Where it is implemented |
|---|---|
| Imbalanced real dataset and explanation | README and dashboard overview |
| At least two classifiers | `app.py` model training section |
| Handle class imbalance | Balanced class weights and stratification |
| Precision, recall, F1, ROC-AUC | Metrics comparison table |
| Confusion matrix heatmaps | Confusion matrices section |
| ROC curves | ROC comparison section |
| Model preference analysis | Model selection analysis section |
| Clean and readable implementation | Functions, descriptive names, comments and requirements |

## Author

Add your name, course, department, institution and submission date here before submitting.
