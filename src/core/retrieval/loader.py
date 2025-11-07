from langchain_community.document_loaders import PyPDFLoader, UnstructuredWordDocumentLoader, TextLoader
from langchain_core.documents import Document
import logging, os

def load_document(file_path: str) -> list[Document]:
    """
    Đọc file dựa trên phần mở rộng và trả về danh sách Document.
    Hỗ trợ PDF, DOCX, TXT.
    """
    try:
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".docx":
            # Docx2txtLoader thường fail nếu docx có bảng, hình hoặc metadata lạ
            loader = UnstructuredWordDocumentLoader(file_path)
        elif ext == ".txt":
            loader = TextLoader(file_path, encoding='utf-8')
        else:
            logging.warning(f"Unsupported file type: {ext}")
            return []
        
        documents = loader.load()

        # Kiểm tra nội dung rỗng
        documents = [doc for doc in documents if doc.page_content.strip()]
        if not documents:
            logging.warning("Document content is empty.")
            return []

        logging.info(f"✅ Loaded {len(documents)} document(s) from {file_path}")
        return documents

    except Exception as e:
        logging.error(f"❌ Error loading document {file_path}: {e}", exc_info=True)
        return []
