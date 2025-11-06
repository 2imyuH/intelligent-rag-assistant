from fastapi import FastAPI, UploadFile, File, HTTPException
import shutil
import os
import logging
from contextlib import asynccontextmanager

# Import các hàm từ project
from src.core.retrieval.loader import load_document
from src.core.retrieval.chunking import chunk_documents
from src.core.retrieval.vector_store import create_vector_store, get_retriever
from src.core.embeddings.embedding_models import get_embedding_model
from src.core.llm.llm_integrations import get_llm
from src.services.qa_service import create_qa_chain

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Biến toàn cục để lưu trữ QA chain (để demo MVP)
app_state = {"qa_chain": None}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Khởi tạo các model nặng khi server bắt đầu
    logger.info("Loading embedding model...")
    app_state["embedding_model"] = get_embedding_model()
    logger.info("Loading LLM (Ollama)...")
    app_state["llm"] = get_llm()
    logger.info("Models loaded.")
    yield
    # Dọn dẹp (nếu cần)
    app_state.clear()
    logger.info("Application shutdown.")


app = FastAPI(
    title="Intelligent Document RAG Assistant API",
    description="API cho phép upload tài liệu và hỏi đáp.",
    lifespan=lifespan
)

@app.post("/upload/", summary="Upload and process a document")
async def upload_document(file: UploadFile = File(...)):
    """
    Nhận file, xử lý (load, chunk, embed) và lưu vào Vector DB.
    """
    upload_dir = "data/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, file.filename)
    
    try:
        # 1. Lưu file tạm
        logger.info(f"Receiving file: {file.filename}")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # 2. Load tài liệu
        logger.info(f"Loading document: {file_path}")
        documents = load_document(file_path)
        if not documents:
            raise HTTPException(status_code=400, detail="Unsupported file type or file is empty.")

        # 3. Chunking
        logger.info("Chunking documents...")
        chunks = chunk_documents(documents)
        
        # 4. Embedding & Lưu vào Vector DB
        logger.info("Creating vector store...")
        embedding_model = app_state.get("embedding_model")
        create_vector_store(chunks, embedding_model)
        
        # 5. Khởi tạo QA Chain
        logger.info("Creating QA chain...")
        retriever = get_retriever(embedding_model)
        llm = app_state.get("llm")
        app_state["qa_chain"] = create_qa_chain(retriever, llm)
        
        logger.info(f"File '{file.filename}' processed successfully.")
        return {"message": f"File '{file.filename}' processed successfully."}

    except Exception as e:
        logger.error(f"Error processing file: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Dọn dẹp file tạm
        if os.path.exists(file_path):
            os.remove(file_path)


@app.post("/ask/", summary="Ask a question about the uploaded document")
async def ask_question(request: dict):
    """
    Nhận câu hỏi từ user và trả về câu trả lời từ RAG chain.
    """
    query = request.get("query")
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    
    qa_chain = app_state.get("qa_chain")
    if not qa_chain:
        raise HTTPException(status_code=400, detail="Please upload a document first.")

    try:
        logger.info(f"Received query: {query}")
        result = qa_chain.invoke({"query": query})
        
        # Format lại source documents cho dễ đọc
        sources = [
            {"source": doc.metadata.get("source", "N/A"), "content": doc.page_content}
            for doc in result.get("source_documents", [])
        ]
        
        return {
            "answer": result.get("result", "No answer found."),
            "sources": sources
        }
    except Exception as e:
        logger.error(f"Error during query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", summary="Health check")
async def root():
    return {"status": "ok", "message": "Welcome to RAG API"}