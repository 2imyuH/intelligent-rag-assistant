from qdrant_client import QdrantClient
from langchain_community.vectorstores import Qdrant
from langchain.embeddings.base import Embeddings
from langchain.docstore.document import Document
from langchain.vectorstores.base import VectorStoreRetriever

# Cấu hình Qdrant
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "my_documents_collection"

def get_qdrant_client(url: str = QDRANT_URL) -> QdrantClient:
    """
    Kết nối tới Qdrant client.
    """
    client = QdrantClient(url=url)
    return client

def create_vector_store(
    chunks: list[Document], 
    embedding_model: Embeddings,
    url: str = QDRANT_URL,
    collection_name: str = COLLECTION_NAME
) -> Qdrant:
    """
    Tạo hoặc nạp (load) một vector store từ Qdrant.
    """
    qdrant = Qdrant.from_documents(
        documents=chunks,
        embedding=embedding_model,
        url=url,
        collection_name=collection_name,
        force_recreate=True, # **Quan trọng**: Xóa collection cũ để làm mới. Bỏ đi nếu muốn nạp chồng
    )
    print(f"Vector store created/updated in collection: {collection_name}")
    return qdrant

def get_retriever(
    embedding_model: Embeddings,
    url: str = QDRANT_URL,
    collection_name: str = COLLECTION_NAME
) -> VectorStoreRetriever:
    """
    Lấy retriever từ một collection Qdrant đã tồn tại.
    """
    client = get_qdrant_client(url=url)
    
    vector_store = Qdrant(
        client=client, 
        collection_name=collection_name, 
        embeddings=embedding_model
    )
    
    # Lấy 3 chunks (k=3) liên quan nhất
    return vector_store.as_retriever(search_kwargs={"k": 3})