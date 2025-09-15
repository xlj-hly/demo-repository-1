import whisper
from pathlib import Path
import chromadb
import numpy as np
from FlagEmbedding import BGEM3FlagModel
import re
import numpy as np

# 初始化组件
print("🔄 加载Whisper模型...")
model = whisper.load_model("model/medium.pt")

print("🔄 加载BGE-M3嵌入模型...")
# 使用本地已下载的 BGE-M3 模型目录（由 download_model.py 落地到 ./model/BAAI/bge-m3）
embedding_model = BGEM3FlagModel(
    "./model/BAAI/bge-m3",
    use_fp16=True,        # CPU 环境建议 False；有 GPU 可改 True
    device="cuda",         # 如有 GPU：改为 "cuda"
    trust_remote_code=True,
)

print("🔄 初始化向量数据库...")
client = chromadb.PersistentClient(path="vector_db")
collection = client.get_or_create_collection(
    name="video_transcripts",
    metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
)

# 文本清理函数
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# 处理MP4文件
mp4_files = list(Path("downloads").glob("*.mp4"))
print(f"📁 找到 {len(mp4_files)} 个MP4文件")

for i, mp4_file in enumerate(mp4_files, 1):
    print(f"\n🎬 处理文件 {i}/{len(mp4_files)}: {mp4_file.name}")
    
    # 转录音频
    result = model.transcribe(str(mp4_file))
    
    # 准备数据
    documents = []
    metadatas = []
    ids = []
    
    for segment in result["segments"]:
        text = clean_text(segment['text'])
        if not text:
            continue
            
        documents.append(text)
        metadatas.append({
            "source": mp4_file.name,
            "start": segment['start'],
            "end": segment['end']
        })
        ids.append(f"{mp4_file.stem}_{i}_{segment['start']}")
    
    # 使用 BGE-M3 生成嵌入向量并存入数据库
    if documents:
        print(f"🔢 使用BGE-M3为 {len(documents)} 个文本片段生成向量...")
        # 存储阶段不加指令；手动做 L2 归一化，兼容所有版本
        outputs = embedding_model.encode(
            documents,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        dense_vecs: np.ndarray = outputs["dense_vecs"]
        dense_vecs = dense_vecs / (np.linalg.norm(dense_vecs, axis=1, keepdims=True) + 1e-12)
        embeddings = dense_vecs.tolist()
        
        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings
        )
    
    print(f"✅ 完成: {mp4_file.name} (添加了 {len(documents)} 个片段)")

print(f"\n🎉 处理完成! 所有转录内容已使用BGE-M3 嵌入并存入向量数据库")

# 示例查询 - 注意 BGE 模型对查询的特殊处理
print("\n🔍 尝试查询示例:")
query = "科技发展趋势"
# 对于 BGE 模型，查询时需要添加指令前缀以获得最佳效果
instruction = "为这个句子生成表示以用于检索相关文章："
query_with_instruction = instruction + query

# 生成查询向量（手动归一化）
q_outputs = embedding_model.encode(
    [query_with_instruction],
    return_dense=True,
    return_sparse=False,
    return_colbert_vecs=False,
)
q_dense: np.ndarray = q_outputs["dense_vecs"]
q_dense = q_dense / (np.linalg.norm(q_dense, axis=1, keepdims=True) + 1e-12)
query_embedding = q_dense.tolist()

# 使用向量进行查询
results = collection.query(
    query_embeddings=query_embedding,
    n_results=3
)

for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
    print(f"{i+1}. {doc[:100]}... (来自: {meta['source']}, 时间: {meta['start']:.1f}s)")