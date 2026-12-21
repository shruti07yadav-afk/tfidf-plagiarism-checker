import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Plagiarism Checker", layout="wide")
st.title("TF-IDF & Cosine Similarity Plagiarism Checker")

REFERENCE_TEXT = (
    "Natural Language Processing is a subfield of artificial intelligence that focuses on "
    "the interaction between computers and human language. It enables machines to read, "
    "analyze, and generate text data using statistical methods and machine learning models. "
    "Common applications include plagiarism detection, sentiment analysis, and machine translation."
)

SAMPLES = {
    "High Similarity (Near Copy)": (
        REFERENCE_TEXT,
        "Natural Language Processing is a branch of artificial intelligence focusing on "
        "the interaction between computers and human language. It allows machines to read, "
        "analyze, and generate text data using statistical methods and machine learning models. "
        "Popular applications include plagiarism detection, sentiment analysis, and machine translation."
    ),
    "Moderate Similarity (Partial Overlap)": (
        REFERENCE_TEXT,
        "Natural Language Processing helps computers understand human language through "
        "machine learning algorithms. Researchers use text analysis techniques for tasks "
        "like sentiment analysis, automatic summarization, and building conversational chatbots."
    ),
    "Low Similarity (Unrelated Topic)": (
        REFERENCE_TEXT,
        "Photosynthesis is the biological process by which green plants convert sunlight, "
        "water, and carbon dioxide into glucose and oxygen. Chlorophyll inside the chloroplasts "
        "absorbs light energy to drive these chemical reactions."
    ),
    "Custom Input (Blank)": ("", "")
}

preset = st.selectbox("Load Sample Reference Text (or choose Custom Input):", list(SAMPLES.keys()))
default_ref, default_suspect = SAMPLES[preset]

col1, col2 = st.columns(2)
with col1:
    doc1 = st.text_area(
        "Reference Document",
        value=default_ref,
        height=250,
        key=f"ref_{preset}",
        placeholder="Paste reference text here..."
    )
with col2:
    doc2 = st.text_area(
        "Suspect Document",
        value=default_suspect,
        height=250,
        key=f"sus_{preset}",
        placeholder="Paste text to check here..."
    )

if st.button("Check Similarity", type="primary"):
    if not doc1.strip() or not doc2.strip():
        st.warning("Enter text in both boxes to compare.")
    else:
        try:
            vectorizer = TfidfVectorizer(stop_words="english")
            tfidf_matrix = vectorizer.fit_transform([doc1, doc2])

            raw_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            score = min(max(float(raw_score), 0.0), 1.0)
            percentage = score * 100

            st.metric("Cosine Similarity", f"{percentage:.2f}%")
            st.progress(score)

            if percentage >= 75:
                st.error("High similarity — likely plagiarized.")
            elif percentage >= 40:
                st.warning("Moderate similarity — possible partial overlap or light edits.")
            else:
                st.success("Low similarity — likely original.")

            feature_names = vectorizer.get_feature_names_out()
            v1 = tfidf_matrix[0].toarray().flatten()
            v2 = tfidf_matrix[1].toarray().flatten()
            contributions = v1 * v2

            df = pd.DataFrame({
                "Term": feature_names,
                "Reference Weight": v1,
                "Suspect Weight": v2,
                "Contribution to Score": contributions
            })
            shared = (
                df[df["Contribution to Score"] > 0]
                .sort_values(by="Contribution to Score", ascending=False)
                .head(10)
            )

            if not shared.empty:
                with st.expander("Top Shared Terms (Dot Product Breakdown)"):
                    st.dataframe(shared.reset_index(drop=True), use_container_width=True)

        except ValueError:
            st.error("Could not compute similarity. Make sure the text contains words other than common stop words.")
