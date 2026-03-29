# app.py
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Qdrant
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import tempfile

load_dotenv()

st.set_page_config(page_title="Medifus Research Lab — POC", page_icon="🧬")
st.title("🧬 Medifus Research Lab")
st.caption("POC — Synthèse intelligente de littérature médicale")

# --- Sidebar : upload PDF ---
with st.sidebar:
    st.header("📄 Articles médicaux")
    uploaded_files = st.file_uploader(
        "Importe des articles PDF (PubMed...)",
        type="pdf",
        accept_multiple_files=True
    )
    chunk_size = st.slider("Taille des chunks", 256, 1024, 512, 128)
    chunk_overlap = st.slider("Overlap", 0, 200, 50, 25)
    index_btn = st.button("🔍 Indexer les documents", type="primary")

# --- Session state ---
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Indexation ---
if index_btn and uploaded_files:
    with st.spinner("Extraction et indexation en cours..."):
        all_docs = []

        # Charger les PDFs
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
            loader = PyPDFLoader(tmp_path)
            all_docs.extend(loader.load())

        # Chunking
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " "]
        )
        chunks = splitter.split_documents(all_docs)

        # Embeddings + Qdrant in-memory
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = Qdrant.from_documents(
            chunks,
            embeddings,
            location=":memory:",
            collection_name="medifus_research"
        )

        # Prompt médical personnalisé
        prompt_template = """Tu es un assistant de recherche médicale expert.
Utilise uniquement les extraits d'articles scientifiques fournis pour répondre.
Si l'information n'est pas dans les documents, dis-le clairement.
Cite toujours la source de tes informations.
Réponds en français de manière précise et structurée.

Contexte documentaire :
{context}

Question du chercheur : {question}

Réponse structurée :"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        # Chain RAG
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.1)
        st.session_state.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )

        st.success(f"✅ {len(chunks)} chunks indexés depuis {len(uploaded_files)} article(s) !")

# --- Chat ---
if st.session_state.qa_chain:
    st.divider()
    st.subheader("💬 Interroger la littérature")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if question := st.chat_input("Ex: Quels sont les effets du diabète sur la fonction rénale ?"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Analyse en cours..."):
                result = st.session_state.qa_chain.invoke({"query": question})
                answer = result["result"]
                sources = result["source_documents"]

                st.write(answer)

                # Afficher les sources
                with st.expander("📚 Sources utilisées"):
                    for i, doc in enumerate(sources):
                        st.markdown(f"**Chunk {i+1}** — Page {doc.metadata.get('page', '?')}")
                        st.caption(doc.page_content[:300] + "...")

                st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.info("👈 Importe des articles médicaux PDF dans la sidebar pour commencer.")