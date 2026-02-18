import os
import json
import hashlib
from typing import List
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_models import ChatOllama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.schema import Document
from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer
import torch

# ✅ Configuration
PDF_DIR = "Data"
LLM_MODEL = "mistral:7b"
OFFLINE_EMBED_MODEL_PATH = "./MiniLM-offline"
HASH_STORE_PATH = "pdf_hashes.json"

# 🔍 CUDA check
print("🔍 Checking CUDA availability...")
print("✅ CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("🖥️ CUDA device:", torch.cuda.get_device_name(0))
else:
    print("❌ CUDA not available. Embeddings will use CPU.")

# ✅ Embedding class
class LocalMiniLMEmbeddings(Embeddings):
    def __init__(self, model_path: str = OFFLINE_EMBED_MODEL_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"📌 Embedding model using device: {self.device}")
        self.model = SentenceTransformer(model_path, device=self.device)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode(text, convert_to_numpy=True).tolist()

# ✅ PDF loader and splitter
def load_and_split_pdf_with_metadata(pdf_path) -> List[Document]:
    loader = PyPDFLoader(pdf_path)
    pages = loader.load_and_split()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000,
        chunk_overlap=400,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(pages)
    for chunk in chunks:
        if chunk.metadata is None:
            chunk.metadata = {}
        chunk.metadata["source_pdf"] = os.path.basename(pdf_path)
    return chunks

# ✅ Vector DB builder
def build_vector_store_for_pdf(chunks, embeddings):
    return FAISS.from_documents(chunks, embeddings)

# ✅ RAG chain setup
def setup_rag_chain(vector_db):
    retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )
    prompt = PromptTemplate.from_template(
        "You are a helpful assistant. Answer the following based on the context.\n\n"
        "Context:\n{context}\n\n"
        "Question: {input}\n"
        "Answer:"
    )
    llm = ChatOllama(
        model=LLM_MODEL,
        keep_alive="2h",
        temperature=0.3,
    )
    docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, docs_chain)

# ✅ Hashing utility
def hash_file(filepath):
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def load_hash_store():
    if os.path.exists(HASH_STORE_PATH):
        with open(HASH_STORE_PATH, "r") as f:
            return json.load(f)
    return {}

def save_hash_store(hash_store):
    with open(HASH_STORE_PATH, "w") as f:
        json.dump(hash_store, f)

# ✅ Main RAG loop
def main():
    embeddings = LocalMiniLMEmbeddings()
    hash_store = load_hash_store()

    print("📄 Loading and processing PDFs (only if changed)...")
    pdf_vectorstores = {}
    pdf_rag_chains = {}

    for filename in os.listdir(PDF_DIR):
        if filename.lower().endswith(".pdf"):
            path = os.path.join(PDF_DIR, filename)
            file_hash = hash_file(path)

            if hash_store.get(filename) == file_hash:
                print(f"✅ Skipping unchanged '{filename}'")
                continue

            print(f"➡️ Processing '{filename}'...")
            chunks = load_and_split_pdf_with_metadata(path)
            print(f"   - Split into {len(chunks)} chunks")
            vector_db = build_vector_store_for_pdf(chunks, embeddings)
            rag_chain = setup_rag_chain(vector_db)

            pdf_vectorstores[filename] = vector_db
            pdf_rag_chains[filename] = rag_chain
            hash_store[filename] = file_hash

    save_hash_store(hash_store)
    print("\n✅ All PDFs loaded and indexed (only changed ones).")
    print("💬 Ask me anything (type 'exit' to quit):")

    while True:
        query = input("\n🔍 Your question: ").strip()
        if query.lower() == "exit":
            print("👋 Goodbye!")
            break
        if not query:
            continue

        answers_found = False
        for pdf_name, rag_chain in pdf_rag_chains.items():
            try:
                result = rag_chain.invoke({"input": query})
                answer = result.get("answer", "").strip()
                if answer:
                    answers_found = True
                    print(f"\n📄 Answer from '{pdf_name}':\n{answer}\n{'-'*40}")
            except Exception as e:
                print(f"[Error with '{pdf_name}': {e}]")

        if not answers_found:
            print("[No relevant answers found in any PDF.]")

if __name__ == "__main__":
    main()
