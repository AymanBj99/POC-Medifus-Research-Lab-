# app.py
import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Qdrant
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

load_dotenv()

st.set_page_config(page_title="Medifus Research Lab — POC", page_icon="🧬")
st.title("🧬 Medifus Research Lab")
st.caption("POC — Synthèse intelligente de littérature médicale | Powered by Groq + LLaMA 3")

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuration")
    groq_api_key = st.text_input("Groq API Key", type="password", 
                                  placeholder="gsk_...")
    st.divider()
    st.header("📄 Articles médicaux")
    uploaded_files = st.file_uploader(
        "Importe des articles PDF (PubMed...)",
        type="pdf",
        accept_multiple_files=True
    )
    chunk_size = st.slider("Taille des chunks", 256, 1024, 512, 128)
    chunk_overlap = st.slider("Overlap", 0, 200, 50, 25)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
    index_btn = st.button("🔍 Indexer les documents", type="primary")

    st.divider()
    st.caption("Stack : Groq + LLaMA 3.1 + HuggingFace Embeddings + Qdrant")

# --- Session state ---
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_count" not in st.session_state:
    st.session_state.doc_count = 0

# --- Indexation ---
if index_btn:
    if not groq_api_key:
        st.error("⚠️ Entre ta Groq API Key dans la sidebar.")
    elif not uploaded_files:
        st.error("⚠️ Importe au moins un article PDF.")
    else:
        with st.spinner("Chargement des embeddings HuggingFace (1ère fois ~30s)..."):
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )

        with st.spinner("Extraction et indexation en cours..."):
            all_docs = []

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

            # Qdrant in-memory
            vectorstore = Qdrant.from_documents(
                chunks,
                embeddings,
                location=":memory:",
                collection_name="medifus_research"
            )

            # Prompt médical
            prompt_template = """Tu es un assistant de recherche médicale expert.
Utilise UNIQUEMENT les extraits d'articles scientifiques fournis pour répondre.
Si l'information n'est pas dans les documents, dis clairement : "Cette information n'est pas disponible dans les articles fournis."
Cite toujours la page source de tes informations.
Réponds en français de manière précise et structurée.

Extraits d'articles :
{context}

Question du chercheur : {question}

Réponse structurée et sourcée :"""

            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            # LLM Groq
            llm = ChatGroq(
                model="llama-3.1-8b-instant",
                temperature=temperature,
                max_tokens=1024,
                api_key=groq_api_key
            )

            # Chain RAG
            st.session_state.qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 4}
                ),
                chain_type_kwargs={"prompt": PROMPT},
                return_source_documents=True
            )
            st.session_state.doc_count = len(chunks)
            st.session_state.messages = []

        st.success(f"✅ {len(chunks)} chunks indexés depuis {len(uploaded_files)} article(s) !")

# --- Interface Chat ---
if st.session_state.qa_chain:
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Chunks indexés", st.session_state.doc_count)
    col2.metric("Modèle", "LLaMA 3.1 8B")
    col3.metric("Temperature", temperature)

    st.subheader("💬 Interroger la littérature médicale")

    # Suggestions de questions
    st.caption("💡 Exemples de questions :")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Quels sont les facteurs de risque principaux ?"):
            st.session_state.suggested = "Quels sont les facteurs de risque principaux ?"
    with col2:
        if st.button("Quels traitements sont recommandés ?"):
            st.session_state.suggested = "Quels traitements sont recommandés ?"

    # Historique des messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Input question
    default_q = st.session_state.get("suggested", "")
    if question := st.chat_input("Ex: Quels sont les effets du diabète sur la fonction rénale ?"):
        st.session_state.suggested = ""
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Analyse de la littérature en cours..."):
                result = st.session_state.qa_chain.invoke({"query": question})
                answer = result["result"]
                sources = result["source_documents"]

                st.write(answer)

                with st.expander("📚 Sources utilisées"):
                    for i, doc in enumerate(sources):
                        st.markdown(f"**Chunk {i+1}** — Page {doc.metadata.get('page', '?')}")
                        st.caption(doc.page_content[:300] + "...")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

    # Bouton reset
    if st.session_state.messages:
        if st.button("🗑️ Nouvelle conversation"):
            st.session_state.messages = []
            st.rerun()

else:
    st.info("👈 Entre ta Groq API Key et importe des articles PDF pour commencer.")
    st.markdown("""
    **Comment démarrer :**
    1. Obtiens ta clé gratuite sur [console.groq.com](https://console.groq.com)
    2. Télécharge 2-3 articles PDF sur [pubmed.ncbi.nlm.nih.gov](https://pubmed.ncbi.nlm.nih.gov)
    3. Entre ta clé dans la sidebar et importe les PDFs
    4. Pose tes questions !
    """)