from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embedding_model(model_name="all-MiniLM-L6-v2"):
    """
    Tải và trả về một model embedding từ HuggingFace.
    Model này chạy local, không cần API key.
    """
    # cache_folder = ".cache/embedding_models" # Tùy chọn: chỉ định nơi lưu cache
    model = HuggingFaceEmbeddings(
        model_name=model_name,
        # cache_folder=cache_folder
    )
    return model

if __name__ == '__main__':
    # Test nhanh xem hàm có hoạt động không
    model = get_embedding_model()
    vector = model.embed_query("Xin chào, đây là một bài test.")
    print(f"Embedding vector dimension: {len(vector)}")
    # print(vector)