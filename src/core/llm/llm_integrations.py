from langchain_community.llms import Ollama

def get_llm(model: str = "llama3", base_url: str = "http://localhost:11434"):
    """
    Khởi tạo và trả về một instance LLM từ Ollama.
    """
    llm = Ollama(
        model=model,
        base_url=base_url
    )
    return llm

if __name__ == '__main__':
    # Test nhanh (Hãy đảm bảo Ollama server đang chạy)
    try:
        llm = get_llm()
        response = llm.invoke("Why is the sky blue?")
        print(response)
    except Exception as e:
        print(f"Error connecting to Ollama. Is it running? Error: {e}")