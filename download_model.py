import os
from huggingface_hub import snapshot_download

# 下载到 ./models/all-MiniLM-L6-v2
snapshot_download(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    local_dir="./models/all-MiniLM-L6-v2",
    resume_download=True,
    force_download=False
)
print("模型下载完成，路径：./models/all-MiniLM-L6-v2")
