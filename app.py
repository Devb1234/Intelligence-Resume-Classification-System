import re
import joblib
import nltk
import pdfplumber
import streamlit as st
from pathlib import Path

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Resume Classifier",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# NLTK setup
# ─────────────────────────────────────────────
@st.cache_resource
def load_nltk():
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords
    return set(stopwords.words("english"))

STOP_WORDS = load_nltk()

# ─────────────────────────────────────────────
# Load Saved Model Components
# ─────────────────────────────────────────────
@st.cache_resource
def load_model_components():
    required = ["model.pkl", "vectorizer.pkl", "label_encoder.pkl"]
    missing  = [f for f in required if not Path(f).exists()]
    if missing:
        return None, None, None, missing
    model = joblib.load("model.pkl")
    tfidf = joblib.load("vectorizer.pkl")
    le    = joblib.load("label_encoder.pkl")
    return model, tfidf, le, []

# ─────────────────────────────────────────────
# Helpers  (must match preprocessing in main.py)
# ─────────────────────────────────────────────
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)


def extract_text_from_pdf(uploaded_file):
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()


def predict_category(raw_text, model, tfidf, le):
    """Return (predicted_label, top5_confidence_dict)."""
    import numpy as np

    cleaned = preprocess_text(raw_text)
    vec     = tfidf.transform([cleaned])
    pred    = model.predict(vec)[0]
    label   = le.inverse_transform([pred])[0]

    confidence = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
        for idx, prob in enumerate(probs):
            confidence[le.inverse_transform([idx])[0]] = round(float(prob) * 100, 2)
    elif hasattr(model, "decision_function"):
        scores  = model.decision_function(vec)[0]
        exp_s   = np.exp(scores - scores.max())
        softmax = exp_s / exp_s.sum()
        for idx, prob in enumerate(softmax):
            confidence[le.inverse_transform([idx])[0]] = round(float(prob) * 100, 2)

    top5 = dict(sorted(confidence.items(), key=lambda x: x[1], reverse=True)[:5])
    return label, top5

# ─────────────────────────────────────────────
# All 24 categories for reference
# ─────────────────────────────────────────────
ALL_CATEGORIES = [
    "ACCOUNTANT", "ADVOCATE", "AGRICULTURE", "APPAREL",
    "ARTS", "AUTOMOBILE", "AVIATION", "BANKING",
    "BPO", "BUSINESS-DEVELOPMENT", "CHEF", "CONSTRUCTION",
    "CONSULTANT", "DESIGNER", "DIGITAL-MEDIA", "ENGINEERING",
    "FINANCE", "FITNESS", "HEALTHCARE", "HR",
    "INFORMATION-TECHNOLOGY", "PUBLIC-RELATIONS", "SALES", "TEACHER",
]

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 Resume Classifier")
    st.markdown(
        "Classifies resumes into **24 job categories** using a "
        "TF-IDF + SVM model trained on 2,484 resumes."
    )
    st.divider()
    st.markdown("**24 Supported Categories:**")
    for cat in ALL_CATEGORIES:
        st.markdown(f"- {cat}")
    st.divider()

# ─────────────────────────────────────────────
# Main Page
# ─────────────────────────────────────────────
st.title("📄 Intelligent Resume Classifier")
st.markdown(
    "Upload a **PDF resume** or paste the text below to predict "
    "the **job category** from 24 possible classes."
)
st.divider()

model, tfidf, le, missing_files = load_model_components()

if missing_files:
    st.error(
        f"❌ Missing files: `{'`, `'.join(missing_files)}`\n\n"
        "Please run `python main.py` first to train and save the model."
    )
    st.stop()

st.success(f"✅ Model loaded — {len(le.classes_)} categories ready.")

# ─────────────────────────────────────────────
# Input Tabs
# ─────────────────────────────────────────────
tab1, tab2 = st.tabs(["📁 Upload PDF", "📝 Paste Text"])
resume_text = ""

with tab1:
    uploaded_file = st.file_uploader(
        "Upload PDF resume", type=["pdf"], label_visibility="collapsed"
    )
    if uploaded_file:
        with st.spinner("Extracting text from PDF ..."):
            try:
                resume_text = extract_text_from_pdf(uploaded_file)
                if resume_text:
                    word_count = len(resume_text.split())
                    st.success(f"✅ Extracted **{word_count:,} words** from the PDF.")
                    with st.expander("👁️ Preview extracted text (first 600 chars)"):
                        st.text(resume_text[:600] + ("..." if len(resume_text) > 600 else ""))
                else:
                    st.warning("⚠️ No text extracted. Try a text-based (not scanned) PDF.")
            except Exception as e:
                st.error(f"PDF error: {e}")

with tab2:
    pasted = st.text_area(
        "Paste resume text here:",
        height=260,
        placeholder="Paste the full resume content here ...",
    )
    if pasted.strip():
        resume_text = pasted.strip()

# ─────────────────────────────────────────────
# Classify Button
# ─────────────────────────────────────────────
st.divider()

if resume_text:
    if st.button("🔍 Classify Resume", use_container_width=True, type="primary"):
        with st.spinner("Analysing ..."):
            try:
                label, confidence = predict_category(resume_text, model, tfidf, le)

                # Result card
                st.markdown("## 🏷️ Prediction Result")
                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
                        border-left: 6px solid #00c9ff;
                        border-radius: 12px;
                        padding: 22px 28px;
                        margin: 12px 0 20px 0;
                    ">
                        <p style="color:#a0c4d8;font-size:13px;margin:0 0 6px 0;
                                  text-transform:uppercase;letter-spacing:1px;">
                            Predicted Job Category
                        </p>
                        <h1 style="color:#00c9ff;margin:0;font-size:34px;
                                   font-weight:800;letter-spacing:1px;">
                            {label}
                        </h1>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Confidence scores
                if confidence:
                    st.markdown("### 📊 Top-5 Confidence Scores")
                    for cat, score in confidence.items():
                        is_top = cat == label
                        st.progress(
                            score / 100,
                            text=f"{'🏆 ' if is_top else ''}{cat}  —  {score:.1f}%",
                        )

                # Stats
                raw_words     = len(resume_text.split())
                cleaned_words = len(preprocess_text(resume_text).split())
                pct_reduction = 100 - int(cleaned_words / max(raw_words, 1) * 100)

                st.divider()
                c1, c2, c3 = st.columns(3)
                c1.metric("📝 Raw Words",      f"{raw_words:,}")
                c2.metric("🧹 After Cleaning", f"{cleaned_words:,}")
                c3.metric("📉 Reduction",      f"{pct_reduction}%")

            except Exception as e:
                st.error(f"Prediction failed: {e}")
else:
    st.info("⬆️ Upload a PDF or paste text above, then click **Classify Resume**.")

# Footer
st.divider()
st.caption(
    "Intelligent Resume Classification System · "
    "24 categories · 2,484 training samples · "
    "TF-IDF (15k features, bigrams) + LinearSVC"
)
