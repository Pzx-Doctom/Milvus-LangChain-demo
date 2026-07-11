"""RAG 问答流水线：Milvus 检索 top-k + DeepSeek 生成 + 医疗免责声明。

使用 LCEL 组装 retriever -> prompt -> llm -> parser。
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_milvus import Milvus

import milvus_compat  # noqa: F401  打 Milvus/langchain-milvus 兼容补丁（必须在建连接前 import）

from config import (
    COLLECTION_NAME,
    MILVUS_HOST,
    MILVUS_PORT,
    TOP_K,
)
from embeddings import get_embeddings, get_llm

SYSTEM_PROMPT = """你是一个严谨、专业的医疗问答助手。请严格依据下面提供的【已知信息】回答用户问题，
不要编造知识库之外的医学结论或用药剂量。如果【已知信息】不足以回答，请如实说明
"根据现有资料无法给出确切答案，建议咨询专业医生"。

回答要求：
1. 通俗易懂、条理清晰，必要时分点说明；
2. 涉及用药或治疗仅作科普性提示，并提醒以医生处方为准；
3. 在回答结尾必须附上免责声明：\n"本回答仅供参考，不能替代专业医生的诊断与治疗建议。"
"""

HUMAN_TEMPLATE = """【已知信息】
{context}

【用户问题】
{question}"""

# 模块级缓存，避免每次提问都重建连接与链
_retriever = None
_chain = None


def build_retriever(top_k: int = TOP_K):
    """构建 Milvus 检索器（连接已存在的集合）。"""
    embeddings = get_embeddings()
    vectorstore = Milvus(
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
        connection_args={"host": MILVUS_HOST, "port": MILVUS_PORT},
    )
    return vectorstore.as_retriever(search_kwargs={"k": top_k})


def _get_chain():
    global _chain
    if _chain is None:
        prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", HUMAN_TEMPLATE)]
        )
        _chain = prompt | get_llm() | StrOutputParser()
    return _chain


def answer(question: str, top_k: int = TOP_K) -> dict:
    """给定问题，返回 {answer, sources}；sources 为 [{text, source}]。"""
    global _retriever
    if _retriever is None:
        _retriever = build_retriever(top_k)

    docs = _retriever.invoke(question)
    if not docs:
        return {
            "answer": "抱歉，未能从知识库中检索到相关内容。请先执行数据入库，或尝试换一种问法。",
            "sources": [],
        }

    context = "\n\n".join(d.page_content for d in docs)
    result = _get_chain().invoke({"context": context, "question": question})

    sources = [
        {"text": d.page_content, "source": d.metadata.get("source", "未知")}
        for d in docs
    ]
    return {"answer": result, "sources": sources}


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "感冒了应该注意什么？"
    out = answer(q)
    print("回答：\n", out["answer"])
    print("\n来源：")
    for s in out["sources"]:
        print(f"- [{s['source']}] {s['text'][:80]}...")
