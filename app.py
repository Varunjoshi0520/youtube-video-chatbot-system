import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

st.title("YouTube RAG Chatbot")

# Load embedding model
@st.cache_resource
def load_components():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    llm = ChatOllama(
        model="tinyllama",
        temperature=0.5
    )

    return retriever, llm


retriever, llm = load_components()

query = st.text_input(
    "Ask a question about the YouTube video:"
)

if query:

    docs = retriever.invoke(query)

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    prompt = f"""
Answer ONLY from the provided context.

If the answer is not present in the context,
say:
'I could not find that information in the video.'

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)

    st.subheader("Answer")

    st.write(response.content)