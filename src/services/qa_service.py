from langchain.chains import RetrievalQA
from langchain.vectorstores.base import VectorStoreRetriever
from langchain.llms.base import LLM
from langchain.prompts import PromptTemplate

def create_qa_chain(retriever: VectorStoreRetriever, llm: LLM):
    """
    Tạo ra một chuỗi RetrievalQA để hỏi đáp.
    """
    
    # Tùy chỉnh prompt template (tùy chọn nhưng nên có)
    template = """
    Bạn là một trợ lý AI hữu ích. Chỉ sử dụng thông tin trong CONTEXT được cung cấp để trả lời câu hỏi.
    Nếu bạn không biết câu trả lời, hãy nói rằng bạn không biết, đừng cố bịa ra câu trả lời.
    Trả lời bằng tiếng Việt.

    CONTEXT: {context}

    QUESTION: {question}

    ANSWER:
    """
    QA_PROMPT = PromptTemplate(
        template=template, input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff", # "stuff" = nhồi tất cả context vào 1 prompt
        retriever=retriever,
        return_source_documents=True, # Trả về các chunks nguồn
        chain_type_kwargs={"prompt": QA_PROMPT}
    )
    
    return qa_chain