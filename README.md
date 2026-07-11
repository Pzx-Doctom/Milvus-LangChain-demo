# 医疗领域 RAG Demo（Milvus + LangChain，全国产模型）

一个本地可运行的医疗问答 Demo：文档先经嵌入模型向量化存入 **Milvus**，用户提问时检索相关片段，再交给大模型生成带引用的回答，并附医疗免责声明。

- **向量库**：Milvus standalone（Docker 启动）
- **框架**：LangChain（`langchain-milvus` / `langchain-openai` / `langchain-text-splitters`）
- **嵌入模型**：硅基流动 SiliconFlow `BAAI/bge-m3`（OpenAI 兼容，1024 维）
- **生成模型**：DeepSeek `deepseek-chat`（OpenAI 兼容）
- **界面**：命令行 + Streamlit

---

## 1. 环境准备

- 安装 [Docker Desktop](https://www.docker.com/products/docker-desktop/)（用于启动 Milvus）
- Python 3.10+
- 自备两个 API Key：
  - 硅基流动 `SILICONFLOW_API_KEY`：https://siliconflow.cn
  - DeepSeek `DEEPSEEK_API_KEY`：https://platform.deepseek.com

## 2. 启动 Milvus

```bash
docker compose up -d
```

等待约 1–2 分钟，确认服务健康：

```bash
docker compose ps        # 三个服务状态均为 healthy/running
```

Milvus 默认监听 `localhost:19530`。

## 3. 安装 Python 依赖

建议使用虚拟环境：

```bash
python -m venv .venv
.venv\Scripts\activate     # Windows
# source .venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
```

## 4. 配置密钥

复制模板并填入你自己的 Key：

```bash
cp .env.example .env
```

编辑 `.env`：

```ini
SILICONFLOW_API_KEY=你的硅基流动Key
DEEPSEEK_API_KEY=你的DeepSeekKey
```

> 其他参数（模型名、Milvus 地址、集合名、分块大小、检索 top_k）一般保持默认即可。

## 5. 数据入库

将文档放入 `data/` 目录即可被自动加载，支持格式：

| 格式 | 说明 |
|------|------|
| `*.jsonl` | 每行一个 JSON：`{"category","question","answer"}` |
| `*.txt` / `*.md` | 纯文本 / Markdown |
| `*.pdf` | 自动抽取文本（依赖 pypdf） |

项目已内置 `data/medical_sample.jsonl`（25 条常见病症问答）供首次体验。执行入库：

```bash
python cli.py --ingest
```

首次会创建 Milvus 集合并建立 HNSW 索引，重复执行会先清空再重建。

## 6. 问答

命令行：

```bash
python cli.py --ask "感冒了应该注意什么？"
python cli.py --ask "高血压饮食要注意什么？"
```

Web 界面（推荐）：

```bash
streamlit run app.py
```

浏览器打开提示的地址即可在界面中输入问题、查看回答与参考来源。

## 7. 替换成你自己的医疗资料

1. 把你的 PDF / TXT / MD / JSONL 放进 `data/`；
2. 重新运行 `python cli.py --ingest` 覆盖入库；
3. 直接提问即可。

> 注意：示例数据为通用科普内容，仅供演示。真实医疗场景请确保资料来源合规、准确。

## 项目结构

```
embedding_database_test/
├── docker-compose.yml   # Milvus standalone 编排
├── requirements.txt
├── .env.example
├── config.py            # 读取 .env 的集中配置
├── embeddings.py        # SiliconFlow 嵌入 / DeepSeek 生成封装
├── ingest.py            # 多格式加载 + 分块 + 入库
├── rag.py               # 检索 + LCEL 生成 + 免责声明
├── app.py               # Streamlit 界面
├── cli.py               # 命令行入口
├── data/
│   └── medical_sample.jsonl
└── README.md
```

## 常见问题

- **Milvus 连不上**：确认 `docker compose ps` 中 milvus 状态正常，且 `.env` 的 `MILVUS_HOST/PORT` 与本地一致。
- **嵌入报 401**：检查 `SILICONFLOW_API_KEY` 是否正确、账户有余额。
- **生成报 401**：检查 `DEEPSEEK_API_KEY` 是否正确。
- **维度不匹配**：bge-m3 为 1024 维，`EMBEDDING_DIM` 不要改动；换其它嵌入模型时需同步修改该值并重新入库。
