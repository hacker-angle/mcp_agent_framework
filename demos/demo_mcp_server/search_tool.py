# demos/demo_mcp_server/search_tool.py
import requests
from typing import Dict, Any

def web_search(query: str, page_num: int = 1) -> str:
    """模拟联网搜索工具，可替换真实搜索引擎API"""
    mock_data = {
        "2026人工智能趋势": "1. 多模态本地轻量化大模型普及；2. 行业垂直Agent落地；3. CPU向量检索大规模商用；4. MCP标准化工具调用生态成型",
        "MCP协议": "MCP是标准化工具调用协议，支持远程HTTP服务挂载工具，大模型可自主调用外部能力",
        "向量数据库CPU部署": "FAISS CPU可无显卡运行，适合中小知识库本地检索，占用内存低，部署简单"
    }
    if query in mock_data:
        return f"搜索关键词：{query} 第{page_num}页结果：\n{mock_data[query]}"
    return f"搜索关键词：{query} 无匹配公开信息，请更换关键词重试"

# OpenAI标准工具定义
WEB_SEARCH_TOOL_DEF = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "联网搜索外部实时信息，解决模型知识库过时问题",
        "parameters": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "page_num": {"type": "integer", "description": "查询页码，默认1"}
            }
        }
    }
}
