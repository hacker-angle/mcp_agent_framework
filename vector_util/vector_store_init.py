# vector_util/vector_store_init.py
import faiss
import json
import os

VECTOR_INDEX_PATH = "./vector_store/index.faiss"
VECTOR_META_PATH = "./vector_store/meta.json"

def init_empty_vector_store():
    os.makedirs("./vector_store", exist_ok=True)
    # 初始化384维向量索引（all-MiniLM-L6-v2输出维度）
    index = faiss.IndexFlatL2(384)
    faiss.write_index(index, VECTOR_INDEX_PATH)
    with open(VECTOR_META_PATH, "w", encoding="utf-8") as f:
        json.dump({}, f, ensure_ascii=False, indent=2)
    print("空向量库初始化完成")

if __name__ == "__main__":
    init_empty_vector_store()
