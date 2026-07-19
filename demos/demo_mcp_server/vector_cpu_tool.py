# demos/demo_mcp_server/vector_cpu_tool.py
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import json
import os

# 向量库存储路径
VECTOR_INDEX_PATH = "../../vector_store/index.faiss"
VECTOR_META_PATH = "../../vector_store/meta.json"
# 本地离线模型路径
LOCAL_MODEL_PATH = "../../models/all-MiniLM-L6-v2"

# 配置HF国内镜像，防止意外联网超时
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 全局加载向量模型：优先读取本地离线模型，不再在线拉取
if os.path.exists(LOCAL_MODEL_PATH):
    embed_model = SentenceTransformer(LOCAL_MODEL_PATH)
else:
    raise FileNotFoundError(f"本地模型不存在，请先下载模型至 {LOCAL_MODEL_PATH}")

index = None
meta_map = {}

def load_vector_store():
    """加载本地FAISS向量库与元数据"""
    global index, meta_map
    os.makedirs("./vector_store", exist_ok=True)
    if os.path.exists(VECTOR_INDEX_PATH):
        index = faiss.read_index(VECTOR_INDEX_PATH)
    else:
        index = faiss.IndexFlatL2(384)
    if os.path.exists(VECTOR_META_PATH):
        with open(VECTOR_META_PATH, "r", encoding="utf-8") as f:
            meta_map = json.load(f)
    else:
        meta_map = {}

# 启动加载
load_vector_store()

def vector_search(query: str, top_k: int = 3) -> str:
    """CPU向量知识库检索工具"""
    global index, meta_map
    if index.ntotal == 0:
        return "向量库为空，请先使用add_docs_to_vector.py导入文档"
    # 向量化查询
    vec = embed_model.encode([query])
    dists, ids = index.search(np.array(vec, dtype=np.float32), top_k)
    res_lines = []
    for idx, doc_id in enumerate(ids[0]):
        if doc_id in meta_map:
            content = meta_map[str(doc_id)]
            score = 1 - dists[0][idx]/10
            res_lines.append(f"相似度{score:.2f}：{content}")
    return "\n".join(res_lines)

# OpenAI标准工具定义
VECTOR_SEARCH_TOOL_DEF = {
    "type": "function",
    "function": {
        "name": "vector_search",
        "description": "本地CPU向量知识库检索，查询私有文档、行业资料",
        "parameters": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": {"type": "string", "description": "检索问题"},
                "top_k": {"type": "integer", "description": "返回文档数量，默认3"}
            }
        }
    }
}
