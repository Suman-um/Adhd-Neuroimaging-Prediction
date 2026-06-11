# 🧠 ADHD Diagnosis Prediction from Neuroimaging Data

A machine learning pipeline to predict ADHD diagnosis and biological sex from fMRI functional connectivity and demographic features. Achieved **0.88 F1 score on ADHD prediction** and **0.64 F1 on sex classification** using ensemble methods with threshold optimization.

---

## 📊 Results

| Task | Best Threshold | Best F1 Score |
|---|---|---|
| ADHD Diagnosis | 0.303 | **0.8845** |
| Sex Classification | 0.202 | **0.6370** |

---

## 🚀 Key Features

- **Dual-task prediction** — simultaneous ADHD diagnosis and sex classification from neuroimaging data
- **Ensemble Methods** — XGBoost, CatBoost, and stacking ensembles for robust predictions
- **Class Imbalance Handling** — SMOTE oversampling to address skewed class distribution
- **Threshold Optimization** — custom threshold tuning per task to maximize F1 score
- **Feature Engineering** — fMRI functional connectivity features combined with demographic data

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| ML Models | XGBoost, CatBoost, Stacking Ensemble |
| Imbalance Handling | SMOTE (imbalanced-learn) |
| Data Processing | NumPy, Pandas, Scikit-learn |
| Notebook | Google Colab |

---

## 📁 Project Structure

```
adhd-neuroimaging-prediction/
├── adhd_prediction.ipynb      # Main notebook with full pipeline
├── README.md
└── requirements.txt
```

---

## ⚙️ Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/Suman-um/adhd-neuroimaging-prediction.git
cd adhd-neuroimaging-prediction
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Open the notebook**
```bash
jupyter notebook adhd_prediction.ipynb
```
Or open directly in Google Colab.

---

## 💡 Approach

1. **Data Preprocessing** — cleaned fMRI connectivity matrices and demographic features
2. **Feature Engineering** — extracted connectivity-based features and combined with demographic signals
3. **Class Imbalance** — applied SMOTE to oversample minority class for both tasks
4. **Model Training** — trained XGBoost and CatBoost individually, then combined via stacking ensemble
5. **Threshold Tuning** — optimized decision threshold separately for ADHD (0.303) and sex (0.202) to maximize F1
6. **Evaluation** — measured F1 score as primary metric given class imbalance

---

## 📦 Requirements

```
xgboost
catboost
scikit-learn
imbalanced-learn
numpy
pandas
matplotlib
seaborn
```

---
