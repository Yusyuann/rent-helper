# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import streamlit as st
import PyPDF2
import numpy as np
import faiss
from google import genai

API_KEY = st.secrets["GEMINI_API_KEY"]
client = genai.Client(api_key=API_KEY)


# ================= 1. 設定區 =================
# 請把雙引號內的文字，替換成你在階段一複製的 API Key
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# ================= 2. RAG 知識庫與 AI 分析引擎 =================
@st.cache_resource
def build_vector_db(file_path="law_rules.txt"):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        return None, None

    chunks = [chunk.strip() for chunk in content.split("\n\n") if chunk.strip()]
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunks,
    )
    embeddings = np.array([e.values for e in response.embeddings], dtype="float32")
    
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index, chunks

def retrieve_laws(query_text, index, chunks, top_k=3):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[query_text],
    )
    query_vec = np.array([response.embeddings[0].values], dtype="float32")
    distances, indices = index.search(query_vec, top_k)
    retrieved = [chunks[i] for i in indices[0] if i < len(chunks)]
    return "\n---\n".join(retrieved)

def analyze_contract_with_rag(contract_text, retrieved_laws):
    prompt = f"""
你是一個專業的台灣租屋法律諮詢小幫手，專門協助大學生檢查租賃契約。
請根據【參考法規庫】，審查使用者提供的【待測租屋契約條文】。

【參考法規庫】：
{retrieved_laws}

【待測租屋契約條文】：
{contract_text}

請注意：房東常會用委婉字眼包裝違法條款（例如「戶口不可設於此處」、「一度電6.5元」），請透過語意理解抓出風險！

請按照以下格式輸出健檢結果（若完全無違規請直接回覆「🟢 綠燈安全提示：未偵測到常見違法霸王條款，但簽約前仍需人工核對水電費率與屋況點交清單。」）：
1. 標示風險等級（🔴 高風險-違法無效 / 🟡 需注意-對房客不利）。
2. 寫出「違反法規依據」。
3. 提供「白話文風險說明」。
4. 提供可直接複製的「建議修改條文範本」。
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text

# ================= 3. 網頁介面設計 =================
st.set_page_config(page_title="租屋契約風險自動檢查小幫手", layout="wide")
st.title("🏠 租屋契約風險自動檢查小幫手")
st.write("專為租屋族與大學生設計，結合《住宅租賃定型化契約》RAG 知識庫與 AI 語意分析。")

index, law_chunks = build_vector_db("law_rules.txt")
if index is None:
    st.error("❌ 找不到 `law_rules.txt`！請確認它跟 app.py 放在同一個資料夾。")
    st.stop()

input_method = st.radio("請選擇契約輸入方式：", ("直接貼上契約文字", "上傳契約檔案 (PDF/TXT)"))
contract_text = ""

if input_method == "直接貼上契約文字":
    contract_text = st.text_area("請在此貼上租屋契約條文：", height=180, placeholder="例如：本屋電費一度一律6.5元，且房客戶口不可設於此處...")
else:
    uploaded_file = st.file_uploader("請上傳 PDF 或 TXT 檔案", type=["pdf", "txt"])
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".txt"):
                contract_text = uploaded_file.read().decode("utf-8")
            elif uploaded_file.name.endswith(".pdf"):
                pdf_reader = PyPDF2.PdfReader(uploaded_file)
                for page in pdf_reader.pages:
                    contract_text += page.extract_text() + "\n"
            st.success("✅ 資料已載入，請點擊下方按鈕開始健檢！")
        except Exception:
            st.error("❌ 檔案讀取失敗或已損毀，請重新上傳。")

if st.button("🔍 開始契約風險健檢"):
    if not contract_text.strip():
        st.warning("⚠️ 內容為空或檔案格式不符，請重新上傳 PDF/TXT 檔或貼上純文字！")
    elif "請在這裡貼上" in API_KEY:
        st.error("⚠️ 你忘記在程式碼第 9 行填入 Google Gemini API Key 囉！")
    else:
        with st.spinner("🧠 正在比對法規知識庫並進行 AI 語意分析..."):
            relevant_laws = retrieve_laws(contract_text, index, law_chunks, top_k=3)
            result_report = analyze_contract_with_rag(contract_text, relevant_laws)
            
            st.divider()
            st.subheader("📊 契約健檢結果報告")
            st.markdown(result_report)
            
            with st.expander("📚 查看本次 AI 參考的底層法規片段 (RAG 檢索結果)"):
                st.text(relevant_laws)
            
            st.download_button(
                label="📥 下載健檢摘要報告 (TXT)",
                data=result_report,
                file_name="租屋契約健檢報告.txt",
                mime="text/plain"
            )
