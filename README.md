# 🤖 Intelligent Resume Classification System

An end-to-end NLP + Machine Learning + BERT pipeline for automatically classifying resumes into job categories.

---

## 📁 Project Structure

```
project/
├── Resume.csv              ← Your dataset (place here)
├── main.py                 ← Complete ML pipeline (script)
├── main.ipynb              ← Same pipeline as Jupyter Notebook
├── app.py                  ← Streamlit web application
├── requirements.txt        ← All dependencies
├── model.pkl               ← Saved model (generated after training)
├── vectorizer.pkl          ← Saved TF-IDF vectoriser (generated)
└── label_encoder.pkl       ← Saved label encoder (generated)
```

---

## ⚙️ Setup

### 1. Clone / download the project
```bash
cd project/
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Place your dataset
Put `Resume.csv` in the project root. The file must have two columns: `Resume` and `Category`.

---

## 🚀 Run the ML Pipeline

### Option A — Python script
```bash
python main.py
```

### Option B — Jupyter Notebook
```bash
jupyter notebook main.ipynb
```

Running the pipeline will:
- Perform EDA and save `category_distribution.png`
- Train Logistic Regression, Naive Bayes, SVM, Random Forest
- Evaluate and save `confusion_matrix.png`
- Save `accuracy_comparison.png`
- Save `model.pkl`, `vectorizer.pkl`, `label_encoder.pkl`
- Run BERT classification (requires `sentence-transformers`)

---

## 🖥️ Run the Streamlit Web App

> ⚠️ Run `main.py` first to generate the `.pkl` files.

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

### App Features
- Upload a **PDF resume** → auto text extraction via pdfplumber
- OR **paste plain text** directly
- Instant category prediction
- Top-5 confidence scores with progress bars
- Word count statistics

---

## 📊 Week-wise Implementation

| Week | Task |
|------|------|
| 1–2 | Load dataset, EDA, null check, category distribution |
| 3 | Text preprocessing (lowercase, clean, stopword removal) |
| 4 | TF-IDF + Label Encoding + Logistic Regression |
| 5 | Naive Bayes, SVM, Random Forest — comparison |
| 6 | Confusion Matrix, Classification Report, Cross-validation |
| 7 | Prediction function |
| 8 | Improved TF-IDF (bigrams, sublinear_tf) |
| 9 | Accuracy comparison bar chart |
| 10 | PDF parsing with pdfplumber |
| 11 | Save model artefacts (.pkl) |
| 12 | Final end-to-end testing |
| 🔥 | BERT embeddings + SVM classifier |

---

## 🔥 BERT

Uses `sentence-transformers` (`all-MiniLM-L6-v2`) for efficient BERT embeddings. Trains an SVM classifier on top. No GPU required but GPU will speed it up significantly.

```bash
pip install sentence-transformers
```

---

## 📦 Key Libraries

| Library | Purpose |
|---------|---------|
| pandas, numpy | Data manipulation |
| scikit-learn | ML models & evaluation |
| nltk | Stopwords |
| pdfplumber | PDF text extraction |
| matplotlib, seaborn | Visualisation |
| joblib | Model serialisation |
| transformers, sentence-transformers | BERT |
| streamlit | Web app |

---

## 📝 Notes

- Only `Resume` and `Category` columns are used from the CSV.
- The Streamlit app (`app.py`) is completely separate from `main.py` — no mixing.
- BERT results are automatically added to the accuracy comparison graph if available.
