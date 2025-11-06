import streamlit as st
import requests
import time

# Cấu hình API endpoint
FASTAPI_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Trợ lý Tài liệu Thông minh", layout="wide")
st.title("🧠 Trợ lý Tài liệu Thông minh (RAG MVP)")

# --- Sidebar cho việc Upload ---
with st.sidebar:
    st.header("Tải Lên Tài Liệu")
    uploaded_file = st.file_uploader(
        "Chọn một file PDF, DOCX, hoặc TXT", 
        type=["pdf", "docx", "txt"]
    )

    if uploaded_file is not None:
        if st.button("Xử Lý Tài Liệu"):
            with st.spinner("Đang xử lý tài liệu... (có thể mất vài phút)"):
                try:
                    files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    
                    response = requests.post(f"{FASTAPI_URL}/upload/", files=files, timeout=600)
                    
                    if response.status_code == 200:
                        st.success("Tài liệu đã được xử lý thành công!")
                        st.session_state['processed'] = True
                    else:
                        st.error(f"Lỗi khi xử lý: {response.text}")
                except Exception as e:
                    st.error(f"Đã xảy ra lỗi: {e}")

# --- Khu vực Chat chính ---
st.header("Hỏi Đáp Về Tài Liệu")

if 'processed' not in st.session_state:
    st.warning("Vui lòng tải lên và xử lý một tài liệu ở thanh bên.")
    st.session_state['processed'] = False

# Khởi tạo lịch sử chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Hiển thị các tin nhắn cũ
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Nhận input từ người dùng
if prompt := st.chat_input("Bạn muốn hỏi gì về tài liệu?"):
    if not st.session_state['processed']:
        st.error("Bạn phải xử lý một tài liệu trước khi đặt câu hỏi!")
    else:
        # Thêm tin nhắn của user vào lịch sử
        st.session_state.messages.append({"role": "user", "content": prompt})
        # Hiển thị tin nhắn của user
        with st.chat_message("user"):
            st.markdown(prompt)

        # Gửi câu hỏi đến API
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            message_placeholder.markdown("Thinking...")
            
            try:
                start_time = time.time()
                response = requests.post(f"{FASTAPI_URL}/ask/", json={"query": prompt}, timeout=300)
                end_time = time.time()
                
                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "Không tìm thấy câu trả lời.")
                    sources = data.get("sources", [])
                    
                    # Cập nhật câu trả lời
                    message_placeholder.markdown(answer)
                    
                    # Hiển thị nguồn (tùy chọn)
                    with st.expander(f"Xem Nguồn (tìm thấy {len(sources)} nguồn) - Mất {end_time - start_time:.2f}s"):
                        for i, src in enumerate(sources):
                            st.write(f"**Nguồn {i+1} (từ file: {src.get('source', 'N/A')})**")
                            st.caption(src.get("content", ""))
                    
                    # Thêm câu trả lời của bot vào lịch sử
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                else:
                    message_placeholder.error(f"Lỗi từ API: {response.text}")
                    st.session_state.messages.append({"role": "assistant", "content": f"Lỗi: {response.text}"})

            except Exception as e:
                message_placeholder.error(f"Lỗi kết nối API: {e}")
                st.session_state.messages.append({"role": "assistant", "content": f"Lỗi: {e}"})