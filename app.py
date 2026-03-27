# =====================================================
# Resume Classification System
# =====================================================

import streamlit as st
import re
import joblib
import pandas as pd
import pdfplumber
import nltk
import spacy

from datetime import datetime
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from spacy.cli import download

import matplotlib.pyplot as plt
import plotly.express as px
from wordcloud import WordCloud

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------

st.set_page_config(
    page_title="Resume Classification System",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Resume Classification System")
st.markdown("---")

st.markdown("""
<style>

.stApp {
    background-color: #eef2f7;
}

h1, h2, h3 {
    color: #1f4e79;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>

.stApp {
    background-color: #eef2f7;
}

h1 {
    color: #1f4e79;
}

h2, h3 {
    color: #2c6ca0;
}

p, div {
    color: #333333;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>

.stApp {
    background-color: #eef2f7;
}

/* Selectbox */
div[data-baseweb="select"] > div {
    background-color: white !important;
    color: #333 !important;
    border-radius: 8px;
}

/* Dropdown options */
div[role="option"] {
    color: black !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------
# NLP SETUP
# -----------------------------------------------------

nltk.download("stopwords", quiet=True)

try:
    nlp = spacy.load("en_core_web_sm")
except:
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# -----------------------------------------------------
# LOAD MODEL
# -----------------------------------------------------

@st.cache_resource
def load_model():
    model = joblib.load("models/resume_classifier_nb_pipeline.pkl")
    label_encoder = joblib.load("models/label_encoder.pkl")
    return model, label_encoder

model, label_encoder = load_model()

# -----------------------------------------------------
# TEXT EXTRACTION
# -----------------------------------------------------

def extract_text_from_pdf(file):

    full_text = []

    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text.append(text)

    return " ".join(full_text)


def extract_text_from_docx(file):

    from docx import Document

    doc = Document(file)
    full_text = []

    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)

    for table in doc.tables:
        for row in table.rows:
            row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                full_text.append(row_text)

    return " ".join(full_text)


def extract_text(uploaded_file):

    ext = uploaded_file.name.split(".")[-1].lower()

    if ext == "pdf":
        return extract_text_from_pdf(uploaded_file)

    elif ext == "docx":
        return extract_text_from_docx(uploaded_file)

    else:
        st.error("Only PDF and DOCX supported")
        return ""


# -----------------------------------------------------
# TEXT CLEANING
# -----------------------------------------------------

tokenizer = RegexpTokenizer(r'[A-Za-z][A-Za-z0-9\+\#\.-]*')

stop_words = set(stopwords.words("english"))

def preprocess_resume(text):

    if not text:
        return ""

    text = text.lower()

    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\W+", " ", text)

    doc = nlp(text)

    tokens = []

    for token in doc:

        word = token.text.strip()

        if word in stop_words:
            continue

        if len(word) < 2:
            continue

        tokens.append(word)

    return " ".join(tokens)


# -----------------------------------------------------
# EXPERIENCE EXTRACTION
# -----------------------------------------------------

def calculate_experience(text):

    text = str(text)

    year_match = re.search(r'(\d+(?:\.\d+)?)\s*(years?|yrs?)', text, re.I)

    if year_match:
        return f"{year_match.group(1)} years"

    month_match = re.search(r'(\d+)\s*(months?)', text, re.I)

    if month_match:
        return f"{month_match.group(1)} months"

    return "Not Found"


# -----------------------------------------------------
# SKILLS LIST
# -----------------------------------------------------

skills_list = [

    "python","java","c","c++","c#",
    "javascript","typescript",

    "html","css","bootstrap","react","redux","angular",

    "node js","express js",

    "sql","mysql","postgresql","oracle",

    "git","github","docker","kubernetes","jenkins",

    "aws","azure","gcp"
]


def extract_skills(text):

    text = text.lower()

    found = []

    for skill in skills_list:

        if re.search(r"\b"+re.escape(skill)+r"\b", text):

            found.append(skill)

    return sorted(list(set(found)))


# -----------------------------------------------------
# PREDICTION
# -----------------------------------------------------

def predict_resume(raw_text):

    clean = preprocess_resume(raw_text)

    encoded = model.predict([clean])[0]

    category = label_encoder.inverse_transform([encoded])[0]

    return category


# -----------------------------------------------------
# FILE UPLOAD
# -----------------------------------------------------

uploaded_files = st.file_uploader(
    "Upload Resumes",
    type=["pdf","docx"],
    accept_multiple_files=True
)

if uploaded_files:

    results = []

    progress_bar = st.progress(0)

    for i,file in enumerate(uploaded_files):

        raw_text = extract_text(file)

        if raw_text:

            category = predict_resume(raw_text)

            experience = calculate_experience(raw_text)

            skills = extract_skills(raw_text)

            results.append({

                "File Name":file.name,
                "Job Category":category,
                "Experience":experience,
                "Skills":", ".join(skills)

            })

        progress_bar.progress((i+1)/len(uploaded_files))

    if results:

        df_results = pd.DataFrame(results)

        st.subheader("📊 Classification Results")

        st.dataframe(df_results,use_container_width=True)

        # -----------------------------------------------------
        # DOWNLOAD
        # -----------------------------------------------------

        csv = df_results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download CSV",
            csv,
            "resume_results.csv",
            "text/csv"
        )

        # -----------------------------------------------------
        # CATEGORY FILTER
        # -----------------------------------------------------

        st.subheader("Filter by Category")

        categories = df_results["Job Category"].unique()

        selected = st.selectbox("Select Category",["All"]+list(categories))

        if selected != "All":
            df_filtered = df_results[df_results["Job Category"]==selected]
        else:
            df_filtered = df_results

        st.dataframe(df_filtered)

        # -----------------------------------------------------
        # CATEGORY CHART
        # -----------------------------------------------------

        st.subheader("Job Category Distribution")

        counts = df_results["Job Category"].value_counts()

        fig = px.bar(
            x=counts.index,
            y=counts.values,
            labels={"x":"Category","y":"Count"}
        )

        st.plotly_chart(fig)

        # -----------------------------------------------------
        # EXPERIENCE PIE
        # -----------------------------------------------------

        st.subheader("Experience Distribution")

        exp_counts = df_results["Experience"].value_counts()

        fig2 = px.pie(
            names=exp_counts.index,
            values=exp_counts.values
        )

        st.plotly_chart(fig2)

        # -----------------------------------------------------
        # WORD CLOUD
        # -----------------------------------------------------

        st.subheader("Skills Word Cloud")

        all_skills = " ".join(df_results["Skills"].fillna(""))

        if all_skills.strip():

            wc = WordCloud(
                width=800,
                height=400,
                background_color="white"
            ).generate(all_skills)

            fig_wc,ax = plt.subplots()

            ax.imshow(wc)

            ax.axis("off")

            st.pyplot(fig_wc)

        # -----------------------------------------------------
        # AI SCORE
        # -----------------------------------------------------

        def calculate_ai_score(skills,experience):

            score = 0

            skill_count = len(skills.split(","))

            score += min(skill_count*5,50)

            if "years" in experience:

                try:
                    years = int(experience.split()[0])

                    score += min(years*5,30)

                except:
                    pass

            return min(score,100)

        df_results["AI Score"] = df_results.apply(
            lambda x: calculate_ai_score(x["Skills"],x["Experience"]),
            axis=1
        )

        st.subheader("AI Resume Scores")

        st.dataframe(df_results,use_container_width=True)