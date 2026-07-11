"""数据入库：扫描 data/ 下的 jsonl/txt/md/pdf，分块后用 SiliconFlow 嵌入写入 Milvus。

支持格式：
  - *.jsonl : 每行一个 JSON 对象，字段 question / answer / content / category
  - *.txt   : 纯文本
  - *.md    : Markdown 文本
  - *.pdf   : 用 PyPDFLoader 抽取（需 pypdf）
"""
import glob
import json
import logging
import os

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_milvus import Milvus
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    MILVUS_HOST,
    MILVUS_PORT,
)
from embeddings import get_embeddings
import milvus_compat  # noqa: F401  打 Milvus/langchain-milvus 兼容补丁（必须在建连接前 import）

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _normalize_source(metadata: dict) -> dict:
    """统一 source 为文件名（不含路径），便于界面展示出处。"""
    src = metadata.get("source", "")
    metadata["source"] = os.path.basename(src) if src else "未知"
    return metadata


def _load_jsonl(path: str) -> list[Document]:
    docs: list[Document] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            question = obj.get("question", "")
            answer = obj.get("answer") or obj.get("content") or ""
            category = obj.get("category", "")
            text = f"【{category}】问题：{question}\n回答：{answer}" if question else answer
            docs.append(
                Document(page_content=text, metadata={"source": os.path.basename(path)})
            )
    return docs


def _load_text_like(path: str) -> list[Document]:
    loader = TextLoader(path, encoding="utf-8")
    docs = loader.load()
    for d in docs:
        _normalize_source(d.metadata)
    return docs


def _load_pdf(path: str) -> list[Document]:
    loader = PyPDFLoader(path)
    docs = loader.load()
    for d in docs:
        _normalize_source(d.metadata)
    return docs


def load_all_documents() -> list[Document]:
    """扫描 data/ 目录，加载所有支持格式的原始文档。"""
    documents: list[Document] = []

    for path in glob.glob(os.path.join(DATA_DIR, "*.jsonl")):
        documents.extend(_load_jsonl(path))

    for pattern in ("*.txt", "*.md"):
        for path in glob.glob(os.path.join(DATA_DIR, pattern)):
            documents.extend(_load_text_like(path))

    for path in glob.glob(os.path.join(DATA_DIR, "*.pdf")):
        try:
            documents.extend(_load_pdf(path))
        except Exception as exc:  # 单个 PDF 解析失败不应中断整体入库
            logger.warning("PDF 加载失败 %s: %s", path, exc)

    return documents


def run_ingest() -> int:
    """执行分块 + 嵌入 + 入库，返回写入的向量条数（分块数）。"""
    documents = load_all_documents()
    if not documents:
        logger.warning("data/ 目录下没有可加载的文档。")
        return 0

    logger.info("加载原始文档 %d 篇", len(documents))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info("分块完成，共 %d 个文本块", len(chunks))

    embeddings = get_embeddings()
    Milvus.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection_args={"host": MILVUS_HOST, "port": MILVUS_PORT},
        index_params={
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {"M": 8, "efConstruction": 200},
        },
        drop_old=True,
    )
    logger.info("入库完成：集合=%s，分块数=%d", COLLECTION_NAME, len(chunks))
    return len(chunks)


if __name__ == "__main__":
    count = run_ingest()
    print(f"入库完成，分块数：{count}")
