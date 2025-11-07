# src/core/retrieval/vector_store.py
import traceback
from qdrant_client import QdrantClient
from langchain_community.vectorstores import Qdrant
from langchain.embeddings.base import Embeddings
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "my_documents_collection"

def get_qdrant_client(url: str = QDRANT_URL) -> QdrantClient:
    """Kết nối tới Qdrant client (chạy local hoặc Docker)."""
    client = QdrantClient(url=url)
    return client

def create_vector_store(
    chunks: list[Document],
    embedding_model: Embeddings,
    url: str = QDRANT_URL,
    collection_name: str = COLLECTION_NAME
) -> Qdrant:
    """
    Tạo collection mới hoặc ghi đè nếu đã tồn tại trong Qdrant.
    Dùng .from_documents(...) (tương thích mới).
    """
    print("→ create_vector_store: creating/updating collection...")
    qdrant = Qdrant.from_documents(
        documents=chunks,
        embedding=embedding_model,
        url=url,
        collection_name=collection_name,
        force_recreate=True
    )
    print(f"✅ Vector store created/updated in collection: {collection_name}")
    return qdrant


def _try_from_existing_collection_variants(embedding_model, collection_name, url=None):
    """
    Tương thích langchain-community==0.4.1 + qdrant-client==1.15.1.
    Không dùng 'client=', chỉ truyền url hoặc path.
    """
    try:
        print("Using Qdrant.from_existing_collection(path=None, embedding=..., collection_name=..., url=...)")
        return Qdrant.from_existing_collection(
            path=None,  # positional arg bắt buộc
            embedding=embedding_model,
            collection_name=collection_name,
            url=url  # dùng URL của Qdrant server
        )
    except Exception as e:
        print("❌ from_existing_collection failed:", e)
        raise


def get_retriever(
    embedding_model: Embeddings,
    url: str = QDRANT_URL,
    collection_name: str = COLLECTION_NAME
) -> VectorStoreRetriever:
    """
    Tạo retriever Qdrant tương thích langchain-community==0.4.1.
    """
    qdrant = _try_from_existing_collection_variants(
        embedding_model=embedding_model,
        collection_name=collection_name,
        url=url
    )
    retriever = qdrant.as_retriever(search_kwargs={"k": 3})
    print(f"🔍 Retriever connected to collection: {collection_name}")
    return retriever




if __name__ == "__main__":
    # Kiểm tra nhanh xem Qdrant hoạt động không (local test)
    from langchain_community.embeddings import HuggingFaceEmbeddings

    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    client = get_qdrant_client()
    try:
        print("Qdrant collections:", client.get_collections())
    except Exception as e:
        print("Cannot contact Qdrant server:", e)

    docs = [Document(page_content="Xin chào đây là test Qdrant!")]
    create_vector_store(docs, embedding_model)
    retriever = get_retriever(embedding_model)
    print("Retriever:", retriever)
