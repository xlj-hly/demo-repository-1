import numpy as np
from FlagEmbedding import BGEM3FlagModel


def main() -> None:
    # 加载 BGEM3 模型（如已通过 download_model.py 缓存，会直接复用缓存）
    model = BGEM3FlagModel(
        "./BAAI/bge-m3",  # 使用本地目录（download_model.py 使用 local_dir 下载）
        use_fp16=True,     # CPU 环境建议 False；有 GPU 再改 True
        device="cuda",      # 有 GPU 再改为 "cuda"
        trust_remote_code=True,
    )

    # 准备两段文本做健康检查（中英文）
    texts = [
        "今天天气很好，我们去公园散步。",
        "The weather is nice today, let's take a walk in the park.",
    ]

    # 编码：返回 dense/sparse/colbert 多种向量，最常用 dense
    outputs = model.encode(
        texts,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    dense_vecs: np.ndarray = outputs["dense_vecs"]  # shape: (N, D)
    # 手动做 L2 归一化，避免不兼容版本把 normalize_embeddings 透传给 tokenizer
    dense_vecs = dense_vecs / (np.linalg.norm(dense_vecs, axis=1, keepdims=True) + 1e-12)

    print("embeddings shape:", dense_vecs.shape)

    # 计算余弦相似度矩阵
    def cosine_sim_matrix(x: np.ndarray) -> np.ndarray:
        x_norm = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
        return np.matmul(x_norm, x_norm.T)

    sim = cosine_sim_matrix(dense_vecs)
    print("cosine similarity matrix:\n", sim)

    # 自检：对角线应接近 1
    assert sim[0, 0] > 0.99 and sim[1, 1] > 0.99, "自检失败：对角相似度异常"
    print("模型可用：加载成功、编码成功、相似度计算成功。")


if __name__ == "__main__":
    main()
