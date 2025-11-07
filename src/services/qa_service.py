from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.language_models import LLM
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import VectorStoreRetriever


def create_qa_chain(retriever: VectorStoreRetriever, llm: LLM):
    """
    Tạo chain QA theo chuẩn LangChain 1.x (không còn dùng RetrievalQA cũ)
    """

    # Prompt
    prompt = ChatPromptTemplate.from_template("""
    Bạn là một trợ lý AI hữu ích. 
    Chỉ sử dụng thông tin trong CONTEXT được cung cấp để trả lời câu hỏi.
    Nếu bạn không biết, hãy trả lời "Tôi không biết".
    Trả lời bằng tiếng Việt.

    CONTEXT:
    {context}

    QUESTION:
    {question}
    """)

    # Chain = (truy vấn -> tìm context -> ghép prompt -> chạy LLM)
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain
