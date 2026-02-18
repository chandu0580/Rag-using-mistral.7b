from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import os

from test import (
    LocalMiniLMEmbeddings,
    load_and_split_pdf_with_metadata,
    build_vector_store_for_pdf,
    setup_rag_chain,
    PDF_DIR
)

# Initialize embeddings and RAG chains
embeddings = LocalMiniLMEmbeddings()
pdf_rag_chains = {}

# Lifespan event: Load and prepare PDFs on startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("📄 Loading and processing PDFs at startup...")
    for filename in os.listdir(PDF_DIR):
        if filename.endswith(".pdf"):
            chunks = load_and_split_pdf_with_metadata(os.path.join(PDF_DIR, filename))
            vector_db = build_vector_store_for_pdf(chunks, embeddings)
            rag_chain = setup_rag_chain(vector_db)
            pdf_rag_chains[filename] = rag_chain
    print("✅ All PDFs loaded.")
    yield  # App runs during this time

# Initialize FastAPI app
app = FastAPI(lifespan=lifespan)

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request body model
class QueryRequest(BaseModel):
    question: str

# API endpoint to ask a question to all PDFs
@app.post("/ask")
def ask_question(req: QueryRequest):
    out = {}
    for pdf, chain in pdf_rag_chains.items():
        try:
            results = chain.invoke({"input": req.question})
            out[pdf] = results.get("answer","")
        except Exception as e:
            out[pdf] = f"Error: {e}"
    return out
