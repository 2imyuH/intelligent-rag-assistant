from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
import torch

def get_llm(model_choice="qwen"):
    """
    Khởi tạo LLM từ HuggingFace
    
    Lựa chọn model:
    - "vinai": Vinai/PhoGPT-7B5-Instruct (Tiếng Việt tốt nhất, cần 16GB RAM)
    - "qwen": Qwen/Qwen2.5-3B-Instruct (Đa ngôn ngữ, cần 8GB RAM)
    - "phi": microsoft/phi-2 (Nhẹ, thông minh, 6GB RAM)
    - "tiny": TinyLlama/TinyLlama-1.1B-Chat (Siêu nhẹ, 4GB RAM)
    """
    
    models = {
        "vinai": "vinai/PhoGPT-7B5-Instruct",
        "qwen": "Qwen/Qwen2.5-3B-Instruct", 
        "phi": "microsoft/phi-2",
        "tiny": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    }
    
    model_name = models.get(model_choice, models["qwen"])
    print(f"🚀 Đang load model: {model_name}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"💻 Device: {device}")
    
    quantization_config = BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_threshold=6.0
    ) if device == "cuda" else None
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    
    text_gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.3,
        top_p=0.9,
        repetition_penalty=1.1,
        do_sample=True
    )
    
    llm = HuggingFacePipeline(pipeline=text_gen)
    
    print("✅ Model sẵn sàng!\n")
    return llm


def get_llm_simple(model_name="Qwen/Qwen2.5-3B-Instruct"):
    print(f"🚀 Đang load model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.float32
    )
    
    text_gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.3,
        do_sample=True
    )
    
    llm = HuggingFacePipeline(pipeline=text_gen)
    
    print("✅ Sẵn sàng!\n")
    return llm


# ===== DEMO =====
if __name__ == "__main__":
    print("=" * 50)
    print("CÁCH 1: Dùng model presets")
    print("=" * 50)
    llm = get_llm(model_choice="qwen")

    # ⚙️ GỌI ĐÚNG CÁCH (dùng .invoke())
    questions = [
        "Xin chào, bạn là ai?",
        "Giải thích ngắn gọn về RAG trong AI",
        "2 + 2 = ?"
    ]
    
    for q in questions:
        print(f"\n💭 Câu hỏi: {q}")
        response = llm.invoke(q)  # ✅ thay vì llm(q)
        print(f"🤖 Trả lời: {response}\n")
        print("-" * 50)

    # ===== CÁCH 2 =====
    print("\n" + "=" * 50)
    print("CÁCH 2: Chỉ định model cụ thể")
    print("=" * 50)
    # llm2 = get_llm_simple("vilm/vinallama-7b-chat")
    # response = llm2.invoke("Việt Nam có bao nhiêu tỉnh thành?")
    # print(response)
