# vector_util/add_docs_to_vector.py
import faiss
import numpy as np
import json
import os
from sentence_transformers import SentenceTransformer

# 向量库存储路径
VECTOR_INDEX_PATH = "./vector_store/index.faiss"
VECTOR_META_PATH = "./vector_store/meta.json"
# 本地离线模型路径
LOCAL_MODEL_PATH = "./models/all-MiniLM-L6-v2"

# 配置HuggingFace国内镜像兜底，防止意外联网
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def add_texts_to_vector_db(text_list: list[str]):
    # 校验本地模型是否存在
    if not os.path.isdir(LOCAL_MODEL_PATH):
        raise FileNotFoundError(f"本地模型文件夹缺失，请先下载模型至：{LOCAL_MODEL_PATH}")
    # 加载本地离线模型，不再在线拉取
    embed_model = SentenceTransformer(LOCAL_MODEL_PATH)

    # 初始化向量存储目录
    os.makedirs("./vector_store", exist_ok=True)
    # 读取/新建索引
    if os.path.exists(VECTOR_INDEX_PATH):
        index = faiss.read_index(VECTOR_INDEX_PATH)
    else:
        index = faiss.IndexFlatL2(384)
    # 读取/新建元数据
    if os.path.exists(VECTOR_META_PATH):
        with open(VECTOR_META_PATH, "r", encoding="utf-8") as f:
            meta_map = json.load(f)
    else:
        meta_map = {}

    # 向量化文档
    vectors = embed_model.encode(text_list)
    vec_np = np.array(vectors, dtype=np.float32)
    start_id = index.ntotal

    # 写入索引
    index.add(vec_np)
    faiss.write_index(index, VECTOR_INDEX_PATH)

    # 写入元数据映射
    for offset, text in enumerate(text_list):
        doc_id = str(start_id + offset)
        meta_map[doc_id] = text
    with open(VECTOR_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta_map, f, ensure_ascii=False, indent=2)
    print(f"成功入库{len(text_list)}条文档，当前向量库总量：{index.ntotal}")

if __name__ == "__main__":
    # 示例私有知识库文本，可自行替换为文件读取逻辑
    demo_docs = [
        "MCP Agent Framework支持Agent自主调用远程HTTP MCP工具，自动裁剪上下文节省token",
        "FAISS CPU向量数据库无需显卡，适合本地私有知识库检索，占用内存低",
        "Agent会话使用MySQL持久化存储，每个任务分配唯一随机SessionID，支持暂停与人工插入提示词",
        "框架兼容所有遵循OpenAI接口规范的大模型，支持自定义temperature、上下文长度等参数"
    ]
    add_texts_to_vector_db(demo_docs)
