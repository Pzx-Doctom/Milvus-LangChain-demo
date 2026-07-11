"""命令行入口：--ingest 入库 / --ask "问题" 问答。

示例：
  python cli.py --ingest
  python cli.py --ask "感冒了应该注意什么？"
"""
import argparse
import logging

from ingest import run_ingest
from rag import answer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="医疗领域 RAG Demo（Milvus + LangChain）")
    parser.add_argument("--ingest", action="store_true", help="扫描 data/ 并写入 Milvus")
    parser.add_argument("--ask", type=str, metavar="QUESTION", help="对知识库提问")
    args = parser.parse_args()

    if args.ingest:
        count = run_ingest()
        print(f"入库完成，分块数：{count}")
    elif args.ask:
        try:
            result = answer(args.ask)
        except Exception as exc:
            print(f"调用出错：{exc}")
            return
        print("\n回答：\n" + result["answer"])
        if result["sources"]:
            print("\n来源：")
            for s in result["sources"]:
                snippet = s["text"][:80].replace("\n", " ")
                print(f"- [{s['source']}] {snippet}...")
        else:
            print("\n（未检索到相关来源）")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
