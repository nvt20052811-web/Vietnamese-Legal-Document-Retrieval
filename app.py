import streamlit as st
import json
import pickle
import numpy as np
import faiss
import torch
from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import CrossEncoder
from google import genai

# (Dán toàn bộ code Streamlit của bạn vào đây...)
# ==========================================
# 4. GIAO DIỆN STREAMLIT
# ==========================================
st.set_page_config(page_title="Trợ Lý Pháp Luật AI", page_icon="⚖️")
st.title("⚖️ Trợ Lý Pháp Luật AI")
st.write("Nhập tình huống pháp lý của bạn để tra cứu điều luật và mức phạt.")

user_input = st.text_area("Mô tả tình huống:", height=150)

if st.button("Tra cứu ngay"):
    if user_input:
        with st.spinner("Đang tìm kiếm điều luật và phân tích..."):
            # Bước 1: Truy xuất (Retrieval)
            top_chunks = retrieve_and_rerank(user_input)

            if not top_chunks:
                st.warning("Không tìm thấy điều luật nào liên quan.")
            else:
                # Bước 2: Sinh câu trả lời (Generation)
                answer = generate_answer(user_input, top_chunks)

                # Hiển thị kết quả
                st.success("Đã phân tích xong!")
                st.markdown("### 🤖 Trả lời của AI:")
                st.info(answer)

                # Hiển thị nguồn điều luật (để tăng độ tin cậy)
                with st.expander("📚 Xem các điều luật liên quan được trích xuất"):
                    for i, c in enumerate(top_chunks):
                        st.markdown(f"**{i+1}. Chunk ID: {c['chunk_id']}** (Score: {c['score']:.4f})")
                        st.text(chunk_id_to_text.get(c['chunk_id'], "")[:500] + "...")
    else:
        st.warning("Vui lòng nhập tình huống pháp lý!")
