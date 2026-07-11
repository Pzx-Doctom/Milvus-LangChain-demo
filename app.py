"""医疗问答助手 Streamlit 界面（Medical Clean 风格）。"""
import streamlit as st

from rag import answer

PRIMARY = "#0E7C86"
PRIMARY2 = "#14A0A8"

st.set_page_config(page_title="医疗问答助手", page_icon="🩺", layout="centered")

# ===== 自定义样式：医疗清爽风 + 微动效 =====
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=PingFang+SC:wght@400;500;600&display=swap');
    html, body, [class*="css"] {{
        font-family: 'PingFang SC', -apple-system, 'Microsoft YaHei', sans-serif;
        color: #1A2B3C;
    }}
    .stApp {{
        background: linear-gradient(180deg, #F5F8FA 0%, #FFFFFF 100%);
    }}
    .topbar {{
        padding: 28px 0 8px 0;
        text-align: center;
    }}
    .topbar h1 {{
        color: {PRIMARY};
        font-size: 28px;
        font-weight: 600;
        margin: 0;
    }}
    .topbar p {{
        color: #5A6B7B;
        font-size: 15px;
        margin-top: 6px;
    }}
    .answer-card {{
        background: #FFFFFF;
        border: 1px solid #E3EAEF;
        border-left: 4px solid {PRIMARY2};
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 6px 20px rgba(14,124,134,0.08);
        margin-top: 12px;
        animation: fadeIn .35s ease;
    }}
    .source-card {{
        background: #E8F4F5;
        border-radius: 10px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 14px;
    }}
    .disclaimer {{
        margin-top: 22px;
        padding: 12px 16px;
        background: #FFF6F5;
        border: 1px solid #F3D6D2;
        border-radius: 10px;
        color: #C0392B;
        font-size: 13px;
        text-align: center;
    }}
    .stButton > button {{
        background: linear-gradient(135deg, {PRIMARY} 0%, {PRIMARY2} 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 1.4rem;
        font-weight: 600;
        transition: transform .15s ease, box-shadow .15s ease;
    }}
    .stButton > button:hover {{
        transform: scale(1.04);
        box-shadow: 0 8px 18px rgba(20,160,168,0.30);
    }}
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ===== 顶部 =====
st.markdown(
    '<div class="topbar"><h1>🩺 医疗问答助手</h1>'
    "<p>基于 Milvus + LangChain 的 RAG 检索增强 · 嵌入 SiliconFlow / 生成 DeepSeek</p></div>",
    unsafe_allow_html=True,
)

# ===== 提问区 =====
with st.form("qa_form", clear_on_submit=False):
    question = st.text_input(
        "请输入您的健康问题",
        placeholder="例如：感冒了应该注意什么？高血压饮食要注意什么？",
    )
    submitted = st.form_submit_button("提问")

if submitted and question.strip():
    with st.spinner("正在检索医学资料并生成回答…"):
        try:
            result = answer(question.strip())
        except Exception as exc:  # 连接/密钥等异常兜底
            st.error(f"调用出错：{exc}")
            result = None

    if result:
        st.markdown('<div class="answer-card">', unsafe_allow_html=True)
        st.markdown(result["answer"])
        st.markdown("</div>", unsafe_allow_html=True)

        if result["sources"]:
            st.markdown("### 📚 参考来源")
            for i, src in enumerate(result["sources"], 1):
                with st.expander(f"来源 {i}：{src['source']}"):
                    st.markdown(
                        f'<div class="source-card">{src["text"]}</div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.info("本次未检索到相关来源。")

elif submitted and not question.strip():
    st.warning("请先输入您想咨询的问题。")

# ===== 底部免责声明 =====
st.markdown(
    '<div class="disclaimer">⚠️ 本回答仅供参考，不能替代专业医生的诊断与治疗建议。</div>',
    unsafe_allow_html=True,
)
