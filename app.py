
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚"
)

st.title("📚 DocuMind AI")
st.subheader("Intelligent Document Assistant")

st.write("Upload your PDF and ask questions!")

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    st.success("PDF uploaded successfully!")

    st.subheader("Extracted PDF Text")

    if text.strip():

        st.text_area(
            "PDF Content",
            text,
            height=200
        )

        st.success("PDF reading completed!")

        st.divider()

        st.header("🤖 Ask Your PDF")

        question = st.text_input(
            "Enter your question"
        )

        if st.button("Get Answer"):

            if question.strip():

                paragraphs = [
                    p.strip()
                    for p in text.split("\n")
                    if len(p.strip()) > 20
                ]

                if paragraphs:

                    vectorizer = TfidfVectorizer(
                        stop_words="english"
                    )

                    vectors = vectorizer.fit_transform(
                        paragraphs + [question]
                    )

                    scores = cosine_similarity(
                        vectors[-1],
                        vectors[:-1]
                    )[0]

                    best_index = scores.argmax()

                    if scores[best_index] > 0:

                        st.subheader("Answer")

                        st.write(paragraphs[best_index])

                    else:
                        st.warning(
                            "Answer not found in this PDF."
                        )

                else:
                    st.warning("No readable paragraphs found.")

            else:
                st.warning("Please enter a question.")

    else:
        st.warning("No readable text found in PDF.")
