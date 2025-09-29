# -*- coding: utf-8 -*-
"""
inspect_index.py — RAG 索引体检脚本（结构健康 + 检索冒烟 + 自检 + 可选评测）

用法（示例）：
  # 1) 结构健康 + 自检 + 交互式提问
  ./.venv/bin/python scripts/inspect_index.py \
      --index_dir indexes --index_name default --interactive

  # 2) 指定一个问题直接检索
  ./.venv/bin/python scripts/inspect_index.py \
      --index_dir indexes --index_name default --question "项目的目标是什么？" --top_k 5

  # 3) 跑一个小型评测（CSV 列含 question, expected_doc_id）
  ./.venv/bin/python scripts/inspect_index.py \
      --index_dir indexes --index_name default --eval_csv data/eval_small.csv --top_k 5

CSV 说明：
  至少包含列：
    - question : str
    - expected_doc_id : str        # 推荐
  可选列：
    - expected_chunk_id : str      # 更严格，命中到指定 chunk
    - expected_contains : str      # 文本包含判断（若没有 doc_id 时可退而求其次）

输出：
  - 索引元信息检查（模型/维度/文档数/指纹）
  - chunks.parquet 健康（条数/长度分布/重复/空文本）
  - 自检（随机抽样若干 chunk 的 self-retrieval@1）
  - 可选：你提的问题的 Top-K 命中预览
  - 可选：小型评测 Recall@K

注意：
  - 建议在“构建索引的同一虚拟环境”里运行，避免 PyArrow 版本差异导致 parquet 读取报错。
"""

from __future__ import annotations
import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# --- 保证能 import 项目内模块 ---
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.rag.index_store import FaissStore
from src.rag.embed import EmbeddingModel


# ------------------------
# 工具函数
# ------------------------
def read_meta(meta_path: Path) -> Dict:
    data = json.loads(meta_path.read_text("utf-8"))
    must = ["embed_model", "dim", "doc_count", "built_at", "index_name"]
    miss = [k for k in must if k not in data]
    if miss:
        raise RuntimeError(f"meta.json 缺少字段：{miss}")
    return data


def read_chunks_parquet(chunks_path: Path) -> pd.DataFrame:
    """
    兼容某些 PyArrow 版本差异：优先尝试正常读取，失败时用 legacy dataset 或 fastparquet 兜底。
    """
    try:
        return pd.read_parquet(chunks_path, engine="pyarrow")
    except Exception as e1:
        # 尝试 legacy dataset
        try:
            return pd.read_parquet(chunks_path, engine="pyarrow", use_legacy_dataset=True)
        except Exception as e2:
            # 尝试 fastparquet（如未安装，会继续抛错）
            try:
                return pd.read_parquet(chunks_path, engine="fastparquet")
            except Exception as e3:
                raise RuntimeError(
                    f"读取 {chunks_path} 失败：\n"
                    f"- pyarrow 正常读取错误：{e1}\n"
                    f"- pyarrow legacy 读取错误：{e2}\n"
                    f"- fastparquet 读取错误：{e3}\n"
                    "请尽量使用构建索引的同一虚拟环境运行本脚本，或对齐 pyarrow 版本。"
                )


def human_ms(ms: float) -> str:
    return f"{ms:.1f} ms"


def shorten(s: str, width: int = 160) -> str:
    s = s.replace("\n", " ").strip()
    return (s[: width - 1] + "…") if len(s) > width else s


# ------------------------
# 自检/评测逻辑
# ------------------------
def structural_health(df: pd.DataFrame) -> Dict[str, object]:
    lens = (df["end"] - df["start"]).astype(int)
    empty_text = int((df["text"].astype(str).str.len() == 0).sum())
    dup_chunk_id = int(df["chunk_id"].duplicated().sum())

    stats = {
        "chunks": int(len(df)),
        "len_min": int(lens.min()) if len(df) else 0,
        "len_p50": int(lens.quantile(0.5)) if len(df) else 0,
        "len_p95": int(lens.quantile(0.95)) if len(df) else 0,
        "len_max": int(lens.max()) if len(df) else 0,
        "empty_text": empty_text,
        "dup_chunk_id": dup_chunk_id,
        "doc_count_est": int(df["doc_id"].nunique()),
    }
    return stats


def self_retrieval_sanity(
    store: FaissStore,
    chunks: List,
    embed_model_name: str,
    sample_n: int = 20,
    top_k: int = 1,
    seed: int = 42,
) -> Dict[str, object]:
    """
    随机抽 N 个 chunk，用其文本作为查询做 self-retrieval。
    期望：Top-1 命中率很高（>0.9），平均分数接近 1。
    """
    random.seed(seed)
    sample_idx = random.sample(range(len(chunks)), k=min(sample_n, len(chunks)))
    emb = EmbeddingModel(embed_model_name)
    ok = 0
    scores: List[float] = []
    lat_ms: List[float] = []

    for i in sample_idx:
        qtext = chunks[i].text
        t0 = time.time()
        qvec = emb.encode_texts([qtext])
        res = store.search(qvec, top_k=top_k)
        lat_ms.append((time.time() - t0) * 1000.0)
        if res:
            top_idx, top_score = res[0]
            scores.append(float(top_score))
            ok += int(top_idx == i)
        else:
            scores.append(0.0)

    return {
        "samples": len(sample_idx),
        "top1_hit": ok,
        "top1_hit_rate": ok / len(sample_idx) if sample_idx else 0.0,
        "avg_score": (sum(scores) / len(scores)) if scores else 0.0,
        "p50_latency_ms": sorted(lat_ms)[len(lat_ms) // 2] if lat_ms else 0.0,
        "p95_latency_ms": sorted(lat_ms)[int(len(lat_ms) * 0.95)] if lat_ms else 0.0,
    }


def single_query_preview(
    store: FaissStore, chunks: List, embed_model_name: str, question: str, top_k: int = 5
) -> List[Tuple[int, float, str, str]]:
    emb = EmbeddingModel(embed_model_name)
    qvec = emb.encode_texts([question])
    res = store.search(qvec, top_k=top_k)
    out = []
    for idx, score in res:
        c = chunks[idx]
        out.append((idx, score, c.doc_id, shorten(c.text)))
    return out


def eval_recall_at_k(
    store: FaissStore,
    chunks: List,
    embed_model_name: str,
    csv_path: Path,
    top_k: int = 5,
) -> Dict[str, object]:
    import csv

    emb = EmbeddingModel(embed_model_name)
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    idx2doc = [c.doc_id for c in chunks]
    idx2chunk = [c.chunk_id for c in chunks]

    hit_doc = 0
    hit_chunk = 0
    debug_rows = []

    for r in rows:
        q = (r.get("question") or "").strip()
        if not q:
            continue
        expect_doc = (r.get("expected_doc_id") or "").strip()
        expect_chunk = (r.get("expected_chunk_id") or "").strip()
        expect_contains = (r.get("expected_contains") or "").strip()

        qvec = emb.encode_texts([q])
        res = store.search(qvec, top_k=top_k)
        got_docs = {idx2doc[i] for i, _ in res}
        got_chunks = {idx2chunk[i] for i, _ in res}

        ok_doc = bool(expect_doc) and (expect_doc in got_docs)
        ok_chunk = bool(expect_chunk) and (expect_chunk in got_chunks)

        # 如果没有 doc/chunk 期望，但有 contains，就做一次文本包含判定
        ok_contains = False
        if expect_contains and not (expect_doc or expect_chunk):
            for i, _ in res:
                if expect_contains in chunks[i].text:
                    ok_contains = True
                    break

        hit_doc += int(ok_doc)
        hit_chunk += int(ok_chunk or ok_contains)

        debug_rows.append({
            "q": q,
            "ok_doc": ok_doc,
            "ok_chunk_or_contains": (ok_chunk or ok_contains),
            "got_docs": list(got_docs)[:3],
        })

    n = len(rows) or 1
    return {
        "n": len(rows),
        "recall_doc@k": hit_doc / n,
        "recall_chunk_or_contains@k": hit_chunk / n,
        "samples": debug_rows[:10],  # 截取若干行供人工审查
    }


# ------------------------
# 主流程
# ------------------------
def main():
    ap = argparse.ArgumentParser(description="RAG 索引体检脚本")
    ap.add_argument("--index_dir", type=str, default="indexes", help="索引根目录")
    ap.add_argument("--index_name", type=str, default="default", help="索引名")
    ap.add_argument("--question", type=str, default="", help="直接检索一个问题")
    ap.add_argument("--top_k", type=int, default=5, help="Top-K")
    ap.add_argument("--eval_csv", type=str, default="", help="小评测 CSV 路径（含 question, expected_doc_id 等）")
    ap.add_argument("--interactive", action="store_true", help="交互式输入问题做预览")
    ap.add_argument("--selfcheck_samples", type=int, default=20, help="Self-Retrieval 抽样个数")
    args = ap.parse_args()

    index_root = Path(args.index_dir) / args.index_name
    meta_path = index_root / "meta.json"
    chunks_path = index_root / "chunks.parquet"
    faiss_dir = index_root

    # 0) 读 meta & chunks
    if not meta_path.exists():
        raise FileNotFoundError(f"缺少 meta.json：{meta_path}")
    if not chunks_path.exists():
        raise FileNotFoundError(f"缺少 chunks.parquet：{chunks_path}")

    meta = read_meta(meta_path)
    print(f"== Meta ==")
    print(json.dumps({
        "index_name": meta.get("index_name"),
        "embed_model": meta.get("embed_model"),
        "dim": meta.get("dim"),
        "doc_count": meta.get("doc_count"),
        "built_at": meta.get("built_at"),
        "version": meta.get("version"),
        "hash_fingerprint": (meta.get("hash_fingerprint") or "")[:16] + "…",
    }, ensure_ascii=False, indent=2))

    df = read_chunks_parquet(chunks_path)
    print(f"\n== Chunks ==")
    stats = structural_health(df)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if stats["empty_text"] > 0 or stats["dup_chunk_id"] > 0:
        print("⚠️  发现空文本或重复 chunk_id，建议回查抽取/分块流程。")

    # 1) 载入 faiss 索引
    store = FaissStore(dim=int(meta["dim"]))  # 维度会被 load 覆盖
    meta_loaded, chunks = store.load(str(faiss_dir))
    if meta_loaded.dim != meta["dim"]:
        print(f"⚠️  meta.dim({meta['dim']}) 与 索引.dim({meta_loaded.dim}) 不一致。")

    # 2) Self-Retrieval 自检
    print(f"\n== Self-Retrieval@1（随机 {args.selfcheck_samples} 个样本） ==")
    sr = self_retrieval_sanity(
        store, chunks, meta["embed_model"], sample_n=args.selfcheck_samples, top_k=1
    )
    print(json.dumps(sr, ensure_ascii=False, indent=2))

    # 3) 单问题预览
    if args.question:
        print(f"\n== Preview: {args.question} ==")
        res = single_query_preview(store, chunks, meta["embed_model"], args.question, top_k=args.top_k)
        for rank, (idx, score, doc_id, text_short) in enumerate(res, start=1):
            print(f"#{rank:<2} score={score:>6.3f}  doc={doc_id}  chunk={chunks[idx].chunk_id}  | {text_short}")

    # 4) 交互模式
    if args.interactive and not args.question:
        try:
            while True:
                q = input("\nQ > ").strip()
                if not q:
                    break
                res = single_query_preview(store, chunks, meta["embed_model"], q, top_k=args.top_k)
                for rank, (idx, score, doc_id, text_short) in enumerate(res, start=1):
                    print(f"#{rank:<2} score={score:>6.3f}  doc={doc_id}  chunk={chunks[idx].chunk_id}  | {text_short}")
        except (KeyboardInterrupt, EOFError):
            pass

    # 5) 小评测（可选）
    if args.eval_csv:
        csv_path = Path(args.eval_csv)
        if not csv_path.exists():
            print(f"\n⚠️  评测文件不存在：{csv_path}")
        else:
            print(f"\n== Eval: {csv_path} (Top-{args.top_k}) ==")
            ev = eval_recall_at_k(store, chunks, meta["embed_model"], csv_path, top_k=args.top_k)
            # 打印摘要 & 若干样例
            summary = {k: v for k, v in ev.items() if k in ("n", "recall_doc@k", "recall_chunk_or_contains@k")}
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            print("样例（前 10 条）：")
            for r in ev["samples"]:
                print(f"{'✓' if r['ok_doc'] else '✗'}  {shorten(r['q'], 80)}  →  {r['got_docs']}")

    print("\n✅  检查完成。若需要更深入的分析（如 BM25 融合/重排影响），下一步接检索模块即可。")


if __name__ == "__main__":
    main()
