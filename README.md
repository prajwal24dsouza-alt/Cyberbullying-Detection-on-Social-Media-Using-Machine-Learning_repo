# Cyberbullying Detection on Social Media Using Machine Learning

> Python · Scikit-learn · NLP · TF-IDF · Logistic Regression · SVM

A supervised machine-learning pipeline that detects cyberbullying in social media posts, classifying them into **five categories**: *not_cyberbullying*, *gender*, *religion*, *age*, and *ethnicity*.

---

## 📁 Project Structure

```
Cyberbullying Detection on Social Media/
├── main.py                     # End-to-end pipeline entry point
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── src/                        # Source modules
│   ├── __init__.py
│   ├── generate_dataset.py     # Synthetic dataset generator (12K posts)
│   ├── preprocessing.py        # Text cleaning & NLP pipeline
│   ├── feature_engineering.py  # TF-IDF vectoriser factory
│   ├── train.py                # Model training with GridSearchCV
│   └── evaluate.py             # Metrics, confusion matrices, charts
│
├── data/
│   ├── raw/                    # Generated raw CSV dataset
│   └── processed/              # Cleaned & preprocessed dataset
│
├── models/                     # Saved trained models (.joblib)
├── outputs/                    # Evaluation charts & visualisations
└── notebooks/                  # Jupyter notebooks for EDA
    └── eda.ipynb
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
python main.py
```

This single command will:
1. **Generate** a synthetic dataset of 12,000+ social media posts
2. **Preprocess** text (lowercase, URL/mention/emoji removal, lemmatisation)
3. **Split** into 80/20 train/test sets (stratified)
4. **Train** Logistic Regression & Linear SVM with GridSearchCV hyperparameter tuning
5. **Evaluate** both models (classification report, confusion matrix, comparison chart)
6. **Save** trained models to `models/`
7. Launch an **interactive demo** to classify custom text input

---

## 🧪 Methodology

### Text Preprocessing
- Lowercase conversion
- URL, @mention, hashtag symbol removal
- Emoji and non-ASCII character removal
- Punctuation and number removal
- NLTK tokenisation with stopword removal
- WordNet lemmatisation

### Feature Extraction
- **TF-IDF Vectorisation** with unigrams + bigrams (`ngram_range=(1,2)`)
- Sublinear TF scaling (`1 + log(tf)`)
- Max 10,000 features with frequency thresholds

### Models
| Model | Hyperparameters Tuned | Cross-Validation |
|-------|----------------------|------------------|
| **Logistic Regression** | `C ∈ {0.1, 1, 10}`, `max_features ∈ {8K, 10K}` | 5-fold Stratified |
| **Linear SVM** | `C ∈ {0.1, 1, 10}`, `max_features ∈ {8K, 10K}` | 5-fold Stratified |

### Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score (weighted)
- Per-class classification report
- Confusion matrix heatmaps
- Side-by-side model comparison chart

---

## 📊 Expected Results

| Model               | Accuracy | F1 (weighted) |
|---------------------|----------|---------------|
| Logistic Regression | ~88%     | ~0.88         |
| Linear SVM          | ~88%     | ~0.88         |

---

## 📂 Dataset

The pipeline generates a **synthetic dataset** of 12,000 social media posts:

| Category | Description | Distribution |
|----------|-------------|-------------|
| `not_cyberbullying` | Benign posts | ~40% |
| `gender` | Gender-based bullying | ~15% |
| `religion` | Religion-based bullying | ~15% |
| `age` | Age-based bullying | ~15% |
| `ethnicity` | Ethnicity-based bullying | ~15% |

Posts include realistic social media noise: @mentions, #hashtags, emoji, slang, typos, and random casing.

---

## 🛠️ Technologies

- **Python 3.10+**
- **Scikit-learn** — ML models, TF-IDF, GridSearchCV, pipelines
- **NLTK** — Tokenisation, stopwords, lemmatisation
- **Pandas / NumPy** — Data manipulation
- **Matplotlib / Seaborn** — Visualisation
- **Joblib** — Model serialisation

---

## 📝 Author

Prajwal Lawrence D'Souza
