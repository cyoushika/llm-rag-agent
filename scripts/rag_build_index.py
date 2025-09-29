# -*- coding: utf-8 -*-
# sys.path 注入
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from src.common.config import AppConfig
from src.rag.index import build_index

def main():
    cfg = AppConfig.from_env()
    parser = argparse.ArgumentParser(description="Build RAG index (interval-safe chunking).")
    parser.add_argument("--docs_dir", default=getattr(cfg, "data_dir", None) or "./data")
    parser.add_argument("--index_dir", default=getattr(cfg, "index_dir", None) or "./indexes")
    parser.add_argument("--index_name", default=getattr(cfg, "rag_index_name", None) or "default")
    parser.add_argument("--embed_model", default=getattr(cfg, "embed_model", None) or "intfloat/multilingual-e5-small")
    parser.add_argument("--rebuild", action="store_true", help="重建索引（最小闭环推荐）")
    parser.add_argument("--max_chars", type=int, default=1000)
    parser.add_argument("--min_chars", type=int, default=200)
    parser.add_argument("--overlap", type=int, default=120)
    args = parser.parse_args()

    meta, ms = build_index(
        docs_dir=args.docs_dir.rstrip("/") + "/docs",
        index_dir=args.index_dir,
        index_name=args.index_name,
        embed_model_name=args.embed_model,
        rebuild=args.rebuild,
        max_chars=args.max_chars,
        min_chars=args.min_chars,
        overlap=args.overlap,
    )
    print(f"✅ 索引构建完成：{args.index_dir}/{args.index_name}（{ms} ms）")
    print(f"- 文档数：{meta.doc_count}  模型：{meta.embed_model}  维度：{meta.dim}")
    print(f"- 指纹：{meta.hash_fingerprint}  时间：{meta.built_at}")

if __name__ == "__main__":
    main()

