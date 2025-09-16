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


def query_segments(query: str, top_k: int = 5) -> None:
    device = detect_device()
    use_fp16 = device == "cuda"
    model = BGEM3FlagModel(
        "./model/BAAI/bge-m3",
        use_fp16=use_fp16,
        device=device,
        trust_remote_code=True,
    )

    instruction = "为这个句子生成表示以用于检索相关文章："
    q = instruction + query
    outputs = model.encode([q], return_dense=True, return_sparse=False, return_colbert_vecs=False)
    dense = l2_normalize(outputs["dense_vecs"]).tolist()

    client = chromadb.PersistentClient(path="vector_db")
    collection = client.get_or_create_collection(
        name="video_segments",
        metadata={"hnsw:space": "cosine"}
    )
    results = collection.query(query_embeddings=dense, n_results=top_k)

    docs = results.get('documents', [[]])[0]
    metas = results.get('metadatas', [[]])[0]
    dists = results.get('distances', [[]])[0]

    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        score = 1 - dist
        start_ms = meta.get('start_ms', 0)
        end_ms = meta.get('end_ms', 0)
        filename = meta.get('filename', '')
        print(f"{i}. score={score:.4f} [{filename} {start_ms/1000:.1f}-{end_ms/1000:.1f}s] {doc[:120]}...")


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "MVCC是什么"
    query_segments(q, top_k=5)


