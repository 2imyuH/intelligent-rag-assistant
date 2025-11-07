from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document



def chunk_documents(
    documents: list[Document], 
    chunk_size: int = 1000, 
    chunk_overlap: int = 200
) -> list[Document]:
    """
    Chia tài liệu thành các chunks nhỏ hơn.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True, # Thêm vị trí bắt đầu của chunk
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

if __name__ == '__main__':
    docs = [Document(page_content="a" * 2000)] # Một document dài
    chunks = chunk_documents(docs)
    print(f"Split document into {len(chunks)} chunks.")
    print(f"First chunk length: {len(chunks[0].page_content)}")