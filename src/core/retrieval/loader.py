from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.docstore.document import Document
import logging

def load_document(file_path: str) -> list[Document]:
    """
    Đọc file dựa trên phần mở rộng và trả về danh sách các Document.
    """
    try:
        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        elif file_path.endswith(".docx"):
            loader = Docx2txtLoader(file_path)
        elif file_path.endswith(".txt"):
            loader = TextLoader(file_path, encoding='utf-8')
        else:
            logging.warning(f"Unsupported file type: {file_path}")
            return []
            
        documents = loader.load()
        logging.info(f"Loaded {len(documents)} document(s) from {file_path}")
        return documents

    except Exception as e:
        logging.error(f"Error loading document {file_path}: {e}")
        return []

if __name__ == '__main__':
    # Tạo file test
    with open("test.txt", "w", encoding='utf-8') as f:
        f.write("Đây là file text.\nNội dung test.")
    
    docs = load_document("test.txt")
    print(f"Loaded content: {docs[0].page_content}")