import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import chromadb
from FlagEmbedding import BGEM3FlagModel


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)


def detect_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def read_segments(jsonl_path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def main() -> None:
    artifacts_dir = Path("artifacts")
    all_jsonl = sorted(artifacts_dir.glob("**/segments.jsonl"))
    if not all_jsonl:
        print("No segments.jsonl found under artifacts/*/")
        return

    device = detect_device()
    use_fp16 = device == "cuda"
    print(f"Loading BGE-M3 on {device}, fp16={use_fp16}")
    embedding_model = BGEM3FlagModel(
        "./model/BAAI/bge-m3",
        use_fp16=use_fp16,
        device=device,
        trust_remote_code=True,
    )

    client = chromadb.PersistentClient(path="vector_db")
    collection = client.get_or_create_collection(
        name="video_segments",
        metadata={"hnsw:space": "cosine"}
    )

    batch_size = 1000
    for jsonl in all_jsonl:
        items = read_segments(jsonl)
        if not items:
            continue
        print(f"Ingesting {jsonl} with {len(items)} items")

        docs: List[str] = []
        metas: List[Dict[str, Any]] = []
        ids: List[str] = []
        for it in items:
            text = (it.get("text", {}) or {}).get("asr", "").strip()
            if not text:
                continue
            docs.append(text)
            metas.append({
                "video_id": (it.get("source", {}) or {}).get("video_id", ""),
                "filename": (it.get("source", {}) or {}).get("filename", ""),
                "start_ms": (it.get("time", {}) or {}).get("start_ms", 0),
                "end_ms": (it.get("time", {}) or {}).get("end_ms", 0),
                "keyframe_path": (it.get("vision", {}) or {}).get("keyframe_path", ""),
            })
            ids.append(it.get("id", ""))

        if not docs:
            continue

        for i in range(0, len(docs), batch_size):
            chunk_docs = docs[i:i+batch_size]
            chunk_ids = ids[i:i+batch_size]
            chunk_metas = metas[i:i+batch_size]

            outputs = embedding_model.encode(
                chunk_docs,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            dense = outputs["dense_vecs"]
            dense = l2_normalize(dense)
            embeddings = dense.tolist()

            collection.add(
                documents=chunk_docs,
                metadatas=chunk_metas,
                ids=chunk_ids,
                embeddings=embeddings,
            )
        print(f"Done ingest: {jsonl}")


if __name__ == "__main__":
    main()


