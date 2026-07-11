"""集中管理配置：密钥、模型、Milvus 连接、集合名、维度与分块参数。

所有密钥仅从 .env 读取，禁止在代码中硬编码。
"""
import os

from dotenv import load_dotenv

load_dotenv()

# ===== 嵌入模型：硅基流动 SiliconFlow（OpenAI 兼容） =====
EMBEDDING_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
EMBEDDING_BASE_URL = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))

# ===== 生成模型：DeepSeek（OpenAI 兼容） =====
LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
LLM_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# ===== Milvus 连接 =====
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "medical_rag")

# ===== 文本分块参数 =====
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

# ===== 检索参数 =====
TOP_K = int(os.getenv("TOP_K", "3"))
