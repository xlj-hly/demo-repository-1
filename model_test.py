import argparse
import chromadb
import numpy as np
from FlagEmbedding import BGEM3FlagModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(description="端到端 RAG 测试：BGE-M3 检索 + 本地 Transformers LLM 生成")
    parser.add_argument("--query", type=str, default=None, help="要提问的问题（必填或使用默认）")
    parser.add_argument("--llm_model", type=str, default="./model/Qwen/Qwen2.5-3B", help="Transformers 模型ID或本地路径")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="生成最大新标记数")
    parser.add_argument("--top_k", type=int, default=3, help="检索返回条数")
    args = parser.parse_args()
    # 默认问题：若未提供 --query，则使用“MVCC是什么？”
    if not args.query or not args.query.strip():
        args.query = "MySQL事务隔离级别是什么？"

    # 1) 连接向量库
    client = chromadb.PersistentClient(path="vector_db")
    collection = client.get_or_create_collection(
        name="video_transcripts",
        metadata={"hnsw:space": "cosine"},
    )

    # 2) 使用本地 BGE-M3 生成查询向量并检索
    embedder = BGEM3FlagModel(
        "./model/BAAI/bge-m3",
        use_fp16=True,
        device="cuda",
        trust_remote_code=True,
    )
    instruction = "为这个句子生成表示以用于检索相关文章："
    query_for_embed = instruction + args.query.strip()
    q_out = embedder.encode(
        [query_for_embed],
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    q = l2_normalize(q_out["dense_vecs"]).tolist()

    results = collection.query(query_embeddings=q, n_results=args.top_k)
    hits = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    print("\n检索结果:")
    for i, (d, m) in enumerate(zip(hits, metas)):
        print(f"{i+1}. {d[:200]}... | meta: {m}")
    if not hits:
        print("\n未检索到结果。")
        return

    # 使用 Transformers 本地 LLM 生成式回答
    print("\n⚙️ 加载本地 LLM 模型用于生成式回答...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model, use_fast=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.llm_model,
        device_map="auto",
        torch_dtype=torch.float16,
        # load_in_4bit=True,
        trust_remote_code=True,
    )

    def build_prompt(question: str) -> tuple[str, str]:
        system = "你是中文助理。请直接、准确地用中文回答问题。若你不确定，请明确说明不确定。"
        user = f"问题：\n{question}\n\n请用简洁中文回答："
        return system, user

    system_prompt, user_prompt = build_prompt(args.query)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        input_ids = tokenizer.apply_chat_template(messages, return_tensors="pt").to(model.device)
    except Exception:
        prompt = f"{system_prompt}\n\n{user_prompt}"
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    output_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.7,
    )
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print("\nLLM 生成式答案：")
    print(text)


if __name__ == "__main__":
    main()


