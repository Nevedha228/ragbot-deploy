import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import tempfile
import os
import re

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Resume Matcher (ATS)",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 AI Resume Matcher (ATS-Style)")
st.caption("Upload resumes, paste job description, and get ranked candidates")

# ---------------- CONSTANTS ----------------
PERSIST_DIR = "/data/chroma_db"

# ---------------- EMBEDDINGS ----------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = load_embeddings()

# ---------------- LLM ----------------
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0.2
)

# ---------------- HELPERS ----------------
def extract_name(text):
    lines = text.split("\n")[:5]
    for line in lines:
        if len(line.split()) <= 4 and line.isalpha() is False:
            if re.search(r"[A-Z][a-z]+ [A-Z][a-z]+", line):
                return line.strip()
    return "Candidate"

# ---------------- SIDEBAR ----------------
st.sidebar.header("📂 Upload Resumes")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF resumes",
    type="pdf",
    accept_multiple_files=True
)

# ---------------- INDEXING ----------------
if uploaded_files:
    documents = []

    with st.spinner("📄 Indexing resumes..."):
        for pdf in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf.getbuffer())
                temp_path = tmp.name

            loader = PyPDFLoader(temp_path)
            docs = loader.load()

            name = extract_name(docs[0].page_content)

            for d in docs:
                d.metadata["candidate_name"] = name

            documents.extend(docs)
            os.remove(temp_path)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_documents(documents)

        vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=PERSIST_DIR
        )
        vectordb.persist()

    st.sidebar.success("✅ Resumes indexed successfully!")

# ---------------- JOB DESCRIPTION ----------------
st.subheader("📌 Job Description")
job_description = st.text_area(
    "Paste the job description here",
    height=200
)

# ---------------- MATCHING ----------------
if job_description and os.path.exists(PERSIST_DIR):

    vectordb = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings
    )

    if st.button("🚀 Match Candidates"):
        with st.spinner("🤖 Matching candidates..."):
            docs = vectordb.similarity_search(job_description, k=10)

            candidates = {}

            for d in docs:
                name = d.metadata.get("candidate_name", "Candidate")
                candidates.setdefault(name, "")
                candidates[name] += d.page_content + "\n"

            st.subheader("🏆 Ranked Candidates")

            for name, content in candidates.items():
                prompt = f"""
You are an ATS system.

Job Description:
{job_description}

Candidate Resume:
{content}

Provide:
1. Match Score (0-100)
2. Matching Skills
3. Short Professional Summary
"""

                result = llm.invoke(prompt)

                score_match = re.search(r"(\d{1,3})", result.content)
                score = score_match.group(1) if score_match else "N/A"

                with st.container():
                    st.markdown(f"### 👤 {name}")
                    st.progress(min(int(score), 100) if score.isdigit() else 50)
                    st.markdown(f"**Match Score:** {score}%")
                    st.markdown(result.content)
                    st.markdown("---")

# ---------------- CHAT MODE ----------------
st.subheader("💬 Recruiter Chat")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

chat_query = st.text_input("Ask follow-up questions (e.g. best candidate for ML role)")

if chat_query and os.path.exists(PERSIST_DIR):
    vectordb = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings
    )

    docs = vectordb.similarity_search(chat_query, k=5)
    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
You are an AI recruitment assistant.

Context:
{context}

Question:
{chat_query}
"""

    response = llm.invoke(prompt)

    st.session_state.chat_history.append(("You", chat_query))
    st.session_state.chat_history.append(("AI", response.content))

for speaker, msg in st.session_state.chat_history:
    st.markdown(f"**{speaker}:** {msg}")

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("🚀 AI Resume Matcher | Streamlit + LangChain + Chroma + Groq")
