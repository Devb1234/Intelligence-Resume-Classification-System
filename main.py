# ============================================================
# Intelligent Resume Classification System - main.py
# Dataset: Resume.csv  |  2,484 rows  |  24 categories
# Text column  : Resume_str  (renamed to Resume internally)
# Target column: Category
# ============================================================

import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import pdfplumber

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

STOP_WORDS = set(stopwords.words("english"))


# ─────────────────────────────────────────────
# WEEK 1-2 | Load Dataset & Basic EDA
# ─────────────────────────────────────────────

def load_and_eda(filepath="Resume.csv"):
    print("=" * 60)
    print("WEEK 1-2 | Dataset Loading & EDA")
    print("=" * 60)

    df = pd.read_csv(filepath)
    print(f"\n   All columns found: {df.columns.tolist()}")

    # CSV has: ID, Resume_str, Resume_html, Category
    # We use Resume_str as text and Category as label
    df = df[["Resume_str", "Category"]].copy()
    df.rename(columns={"Resume_str": "Resume"}, inplace=True)

    print(f"\n   Shape            : {df.shape}")
    print(f"   Dtypes           :\n{df.dtypes}")
    print(f"\n   Null values      :\n{df.isnull().sum()}")
    print(f"\n   Unique categories: {df['Category'].nunique()}")
    print(f"\n   Category distribution:\n{df['Category'].value_counts().to_string()}")
    print(f"\n   Sample resume (first 300 chars):\n{df['Resume'].iloc[0][:300]}")

    df.dropna(subset=["Resume", "Category"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Plot
    plt.figure(figsize=(16, 6))
    counts = df["Category"].value_counts()
    colors = plt.cm.tab20(np.linspace(0, 1, len(counts)))
    counts.plot(kind="bar", color=colors, edgecolor="black")
    plt.title("Resume Category Distribution  (2,484 resumes · 24 categories)", fontsize=14)
    plt.xlabel("Category")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig("category_distribution.png", dpi=150)
    plt.close()
    print("\n   Saved → category_distribution.png")
    return df


# ─────────────────────────────────────────────
# WEEK 3 | Text Preprocessing
# ─────────────────────────────────────────────

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)


def preprocess_dataset(df):
    print("\n" + "=" * 60)
    print("WEEK 3 | Text Preprocessing")
    print("=" * 60)
    df["Cleaned_Resume"] = df["Resume"].apply(preprocess_text)
    before = df["Resume"].apply(lambda x: len(str(x).split())).mean()
    after  = df["Cleaned_Resume"].apply(lambda x: len(x.split())).mean()
    print(f"   Avg tokens before cleaning : {before:.0f}")
    print(f"   Avg tokens after  cleaning : {after:.0f}")
    print(f"\n   Sample cleaned text:\n{df['Cleaned_Resume'].iloc[0][:300]}")
    return df


# ─────────────────────────────────────────────
# WEEK 4 | TF-IDF + Label Encoding + Logistic Regression
# ─────────────────────────────────────────────

def week4_tfidf_lr(df):
    print("\n" + "=" * 60)
    print("WEEK 4 | TF-IDF + Label Encoding + Logistic Regression")
    print("=" * 60)

    le = LabelEncoder()
    y  = le.fit_transform(df["Category"])
    print(f"   Encoded {len(le.classes_)} classes: {list(le.classes_)}")

    tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
    X     = tfidf.fit_transform(df["Cleaned_Resume"])
    print(f"   TF-IDF matrix: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    acc = accuracy_score(y_test, lr.predict(X_test))
    print(f"\n   Logistic Regression Accuracy: {acc:.4f}  ({acc*100:.2f}%)")

    return X, y, X_train, X_test, y_train, y_test, tfidf, le, lr


# ─────────────────────────────────────────────
# WEEK 5 | Naive Bayes, SVM, Random Forest
# ─────────────────────────────────────────────

def week5_model_comparison(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("WEEK 5 | Model Comparison")
    print("=" * 60)

    models = {
        "Naive Bayes":     MultinomialNB(),
        "SVM (LinearSVC)": LinearSVC(max_iter=2000, random_state=42),
        "Random Forest":   RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }

    results        = {}
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        results[name]        = acc
        trained_models[name] = model
        print(f"   {name:25s}: {acc:.4f}  ({acc*100:.2f}%)")

    return results, trained_models


# ─────────────────────────────────────────────
# WEEK 6 | Evaluation
# ─────────────────────────────────────────────

def week6_evaluation(best_model, X_train, X_test, y_train, y_test, le, model_name="Best"):
    print("\n" + "=" * 60)
    print(f"WEEK 6 | Evaluation — {model_name}")
    print("=" * 60)

    y_pred = best_model.predict(X_test)
    labels = le.classes_

    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=labels))

    cv = cross_val_score(best_model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"   5-Fold CV: {cv.mean():.4f} ± {cv.std():.4f}")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(20, 16))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=True, cmap="Blues")
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=7)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)
    plt.title(f"Confusion Matrix — {model_name}  (24 categories)", fontsize=13)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("   Saved → confusion_matrix.png")


# ─────────────────────────────────────────────
# WEEK 7 | Prediction Function
# ─────────────────────────────────────────────

def predict_resume(text, model, tfidf, le):
    """Predict job category for any raw resume text string."""
    cleaned = preprocess_text(text)
    vec     = tfidf.transform([cleaned])
    pred    = model.predict(vec)
    return le.inverse_transform(pred)[0]


# ─────────────────────────────────────────────
# WEEK 8 | Improved TF-IDF
# ─────────────────────────────────────────────

def week8_improved_tfidf(df, y):
    print("\n" + "=" * 60)
    print("WEEK 8 | Improved TF-IDF (n-grams & tuning)")
    print("=" * 60)

    tfidf_v2 = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        stop_words="english",
    )
    X_v2 = tfidf_v2.fit_transform(df["Cleaned_Resume"])
    print(f"   Improved TF-IDF matrix: {X_v2.shape}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_v2, y, test_size=0.2, random_state=42, stratify=y
    )
    svm_v2 = LinearSVC(max_iter=3000, C=1.0, random_state=42)
    svm_v2.fit(X_tr, y_tr)
    acc_v2 = accuracy_score(y_te, svm_v2.predict(X_te))
    print(f"   Improved TF-IDF + SVM Accuracy: {acc_v2:.4f}  ({acc_v2*100:.2f}%)")

    return tfidf_v2, svm_v2, acc_v2, X_tr, X_te, y_tr, y_te


# ─────────────────────────────────────────────
# WEEK 9 | Accuracy Comparison Graph
# ─────────────────────────────────────────────

def week9_accuracy_graph(results, filename="accuracy_comparison.png"):
    print("\n" + "=" * 60)
    print("WEEK 9 | Accuracy Comparison Graph")
    print("=" * 60)

    names  = list(results.keys())
    accs   = [results[n] for n in names]
    colors = plt.cm.viridis(np.linspace(0.25, 0.9, len(names)))

    plt.figure(figsize=(max(12, len(names) * 2), 6))
    bars = plt.bar(names, accs, color=colors, edgecolor="black", width=0.55)
    for bar, acc in zip(bars, accs):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{acc*100:.2f}%",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )
    plt.ylim(0, 1.08)
    plt.title("Model Accuracy Comparison  —  24-class Resume Classification", fontsize=13)
    plt.ylabel("Accuracy")
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"   Saved → {filename}")


# ─────────────────────────────────────────────
# WEEK 10 | PDF Resume Parsing
# ─────────────────────────────────────────────

def extract_text_from_pdf(pdf_path):
    """Extract plain text from a PDF resume using pdfplumber."""
    print("\n" + "=" * 60)
    print("WEEK 10 | PDF Resume Parsing")
    print("=" * 60)
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    print(f"   Extracted {len(text)} characters from '{pdf_path}'")
    return text.strip()


# ─────────────────────────────────────────────
# WEEK 11 | Save Model Components
# ─────────────────────────────────────────────

def save_model_components(model, tfidf, le):
    print("\n" + "=" * 60)
    print("WEEK 11 | Saving Model Components")
    print("=" * 60)
    joblib.dump(model, "model.pkl")
    joblib.dump(tfidf, "vectorizer.pkl")
    joblib.dump(le,    "label_encoder.pkl")
    print("   Saved: model.pkl")
    print("   Saved: vectorizer.pkl")
    print("   Saved: label_encoder.pkl")


# ─────────────────────────────────────────────
# WEEK 12 | Final Testing
# ─────────────────────────────────────────────

def week12_final_testing(df):
    print("\n" + "=" * 60)
    print("WEEK 12 | Final Testing")
    print("=" * 60)

    model = joblib.load("model.pkl")
    tfidf = joblib.load("vectorizer.pkl")
    le    = joblib.load("label_encoder.pkl")

    samples = df.sample(5, random_state=77)
    print(f"\n{'True Label':<30}  {'Predicted':<30}  Match")
    print("-" * 70)
    for _, row in samples.iterrows():
        pred  = predict_resume(row["Resume"], model, tfidf, le)
        match = "✅" if pred == row["Category"] else "❌"
        print(f"{row['Category']:<30}  {pred:<30}  {match}")

    print("\n   Final testing complete.")
    print("   Run:  streamlit run app.py")


# ─────────────────────────────────────────────
# BERT | Embeddings + Classifier
# ─────────────────────────────────────────────

def bert_classification(df, le):
    """
    BERT sentence embeddings (all-MiniLM-L6-v2) + SVM classifier.
    Runs on CPU; expect ~5-10 min for 2,484 resumes.
    """
    print("\n" + "=" * 60)
    print("BERT | Embeddings + Classifier")
    print("=" * 60)

    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.svm import SVC
    except ImportError:
        print("   sentence-transformers not installed.")
        print("   Run: pip install sentence-transformers")
        return None

    print("   Loading BERT model: all-MiniLM-L6-v2 ...")
    bert_model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = df["Cleaned_Resume"].tolist()
    print(f"   Encoding {len(texts)} resumes ...")
    embeddings = bert_model.encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    )
    print(f"   Embedding shape: {embeddings.shape}")

    y = le.transform(df["Category"])
    X_tr, X_te, y_tr, y_te = train_test_split(
        embeddings, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = SVC(kernel="rbf", C=5, gamma="scale", random_state=42)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    print(f"\n   BERT + SVM Accuracy: {acc:.4f}  ({acc*100:.2f}%)")

    joblib.dump(clf,        "bert_classifier.pkl")
    joblib.dump(bert_model, "bert_model.pkl")
    print("   Saved: bert_classifier.pkl")
    print("   Saved: bert_model.pkl")
    return acc


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    df = load_and_eda("Resume.csv")                                       # Week 1-2
    df = preprocess_dataset(df)                                            # Week 3
    X, y, X_train, X_test, y_train, y_test, tfidf, le, lr = week4_tfidf_lr(df)  # Week 4
    week5_results, week5_models = week5_model_comparison(X_train, X_test, y_train, y_test)  # Week 5

    lr_acc      = accuracy_score(y_test, lr.predict(X_test))
    all_results = {"Logistic Regression": lr_acc, **week5_results}

    best_name  = max(week5_results, key=week5_results.get)
    best_model = week5_models[best_name]
    week6_evaluation(best_model, X_train, X_test, y_train, y_test, le, model_name=best_name)  # Week 6

    # Week 7: predict_resume() is defined above and ready to use

    tfidf_v2, svm_v2, acc_v2, *_ = week8_improved_tfidf(df, y)           # Week 8
    all_results["SVM (Improved TF-IDF)"] = acc_v2

    week9_accuracy_graph(all_results)                                      # Week 9

    # Week 10 — uncomment with a real PDF path:
    # text = extract_text_from_pdf("resume.pdf")
    # print(predict_resume(text, svm_v2, tfidf_v2, le))

    save_model_components(svm_v2, tfidf_v2, le)                           # Week 11

    bert_acc = bert_classification(df, le)                                 # BERT
    if bert_acc is not None:
        all_results["BERT + SVM"] = bert_acc
        week9_accuracy_graph(all_results, "accuracy_comparison_with_bert.png")

    week12_final_testing(df)                                               # Week 12

    print("\n" + "=" * 60)
    print("Pipeline complete! All files saved.")
    print("=" * 60)


if __name__ == "__main__":
    main()
