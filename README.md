# IMDB Sentiment Analysis Using NLP & Machine Learning

An end-to-end Natural Language Processing (NLP) and Machine Learning project for binary sentiment classification (**Positive** vs. **Negative**) on the **50,000-review IMDB Movie Reviews dataset**.

The project covers exploratory data analysis (EDA), text preprocessing, TF-IDF feature extraction, training and evaluating **Logistic Regression** and **LinearSVC** classifiers, generating evaluation artifacts and plots, and exporting the trained model and vectorizer for inference.

---

## Project Structure

```text
IMDB-Sentiment-Analysis-NLP-Project-main/
├── NLP_ML_IMDB (1).ipynb             # Full EDA, model comparison, and reproducible pipeline notebook
├── IMDB Dataset.csv                  # 50,000 IMDB movie reviews (review, sentiment)
├── sentiment_model.pkl               # Saved LinearSVC model (joblib)
├── tfidf_vectorizer.pkl              # Saved TfidfVectorizer (max_features=10000, joblib)
├── classification_report.txt         # Evaluation metrics, confusion matrix, and sample predictions
├── sentiment_distribution.png        # Class distribution bar chart
├── linear_svc_confusion_matrix.png   # LinearSVC confusion matrix heatmap
├── requirements.txt                  # Python package dependencies
└── README.md                         # Project documentation
```

---

## Dataset Overview

- **Source**: IMDB Movie Reviews Dataset (`IMDB Dataset.csv`, 50K reviews from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews))
- **Shape**: `50,000` rows × `2` columns (`review`, `sentiment`)
- **Missing Values**: `0`
- **Class Balance**: Perfectly balanced — `25,000` positive and `25,000` negative reviews

![Sentiment Distribution](sentiment_distribution.png)

---

## Workflow & Features

### 1. Exploratory Data Analysis (EDA)
- Dataset shape, column types, and missing-value verification
- Sentiment class distribution check and bar plot (`sentiment_distribution.png`)
- Sentence count analysis using NLTK's `sent_tokenize`
- Word count and sentence count distribution histograms

### 2. Text Preprocessing
The notebook includes two preprocessing stages:
- **Exploratory preprocessing**: HTML tag removal, lowercasing, punctuation removal, URL removal, digit removal, extra-whitespace cleanup, NLTK stopword filtering, and `WordNetLemmatizer`.
- **Reproducible pipeline (`clean_text`)**: Lowercasing, HTML tag removal (`<.*?>`), non-alphabetic character removal (`[^a-zA-Z\s]`), and whitespace normalization.

### 3. Feature Engineering & Data Split
In the reproducible end-to-end pipeline:
- **Split**: Stratified 80/20 `train_test_split` (`random_state=42`, `stratify=pipeline_labels`) → **40,000** training reviews and **10,000** test reviews (`5,000` Negative, `5,000` Positive).
- **Vectorization**: `TfidfVectorizer(max_features=10000)` fit on training data only (`(40000, 10000)` train matrix, `(10000, 10000)` test matrix).

*(The earlier exploratory section in the notebook also demonstrates `TfidfVectorizer(max_features=5000)` with `LabelEncoder`.)*

### 4. Model Training & Evaluation

#### Reproducible End-to-End Pipeline Results (`max_features=10000`, stratified split)
Saved in [`classification_report.txt`](classification_report.txt):

| Model | Accuracy | Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|---|---|
| **Logistic Regression** (`max_iter=1000`) | **0.8954** | Negative | 0.9004 | 0.8892 | 0.8947 | 5,000 |
| | | Positive | 0.8906 | 0.9016 | 0.8960 | 5,000 |
| **LinearSVC** (`max_iter=3000, random_state=42`) | **0.8907** | Negative | 0.8947 | 0.8856 | 0.8901 | 5,000 |
| | | Positive | 0.8868 | 0.8958 | 0.8913 | 5,000 |

- **LinearSVC Confusion Matrix** (`[[TN, FP], [FN, TP]]`): `[[4428, 572], [521, 4479]]`
- **Exploratory Run (`max_features=5000`)**: `LogisticRegression` achieved `0.8849` accuracy and `LinearSVC` achieved `0.8893` accuracy.
- **Exported Artifacts**: The reproducible pipeline exports the `LinearSVC` classifier (`sentiment_model.pkl`) and `TfidfVectorizer` (`tfidf_vectorizer.pkl`) using `joblib`.

![LinearSVC Confusion Matrix](linear_svc_confusion_matrix.png)

---

## Tech Stack

- **Language**: Python
- **Data & Numerics**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`, `wordcloud`
- **NLP**: `nltk` (`stopwords`, `punkt`, `punkt_tab`, `wordnet`, `omw-1.4`)
- **Machine Learning & Serialization**: `scikit-learn` (`TfidfVectorizer`, `LogisticRegression`, `LinearSVC`, `LabelEncoder`), `xgboost`, `joblib`

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Notebook
Open `NLP_ML_IMDB (1).ipynb` in Jupyter Notebook, JupyterLab, VS Code, or Google Colab and run the cells. Ensure `IMDB Dataset.csv` is in the same working directory as the notebook.

### 3. Run Inference with the Saved Model
You can directly load `sentiment_model.pkl` and `tfidf_vectorizer.pkl` to classify new reviews:

```python
import re
import joblib

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def predict_sentiment(review: str) -> str:
    features = vectorizer.transform([clean_text(review)])
    prediction = model.predict(features)[0]
    return "Positive Review" if prediction == 1 else "Negative Review"

print(predict_sentiment("This movie was amazing and I really enjoyed it"))
print(predict_sentiment("This movie was boring, poorly acted, and a complete waste of time"))
```

Sample output verified in `classification_report.txt`:
- `"This movie was amazing and I really enjoyed it"` → `Positive Review`
- `"This movie was boring, poorly acted, and a complete waste of time"` → `Negative Review`

---

## Future Improvements

- Sequence and transformer-based models (LSTM, BiLSTM, BERT, DistilBERT)
- Hyperparameter tuning (e.g., TF-IDF n-gram ranges, regularization strength `C`)
- Interactive web interface or REST API using FastAPI, Flask, or Streamlit
