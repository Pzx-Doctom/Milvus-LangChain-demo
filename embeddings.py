"""模型封装：嵌入（SiliconFlow）与生成（DeepSeek）。

两者均为 OpenAI 兼容端点，复用 langchain_openai 系列，仅切换
base_url / api_key / model，便于后续替换其他兼容厂商。
"""
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from config import (
    EMBEDDING_API_KEY,
    EMBEDDING_BASE_URL,
    EMBEDDING_MODEL,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
)


def get_embeddings() -> OpenAIEmbeddings:
    """返回 SiliconFlow 的 bge-m3 嵌入模型实例。"""
    if not EMBEDDING_API_KEY:
        raise ValueError("缺少 SILICONFLOW_API_KEY，请在 .env 中配置。")
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=EMBEDDING_API_KEY,
        base_url=EMBEDDING_BASE_URL,
    )


def get_llm(temperature: float = 0.3) -> ChatOpenAI:
    """返回 DeepSeek 生成模型实例。"""
    if not LLM_API_KEY:
        raise ValueError("缺少 DEEPSEEK_API_KEY，请在 .env 中配置。")
    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=temperature,
    )
