# src/mcp_agent/core/mcp_client.py
import requests
import json
from typing import List, Dict, Any
from ..exceptions import McpServerConnectError

class McpHttpClient:
    def __init__(self, mcp_server_url: str, allow_tool_names: List[str]):
        self.base_url = mcp_server_url.rstrip("/")
        self.allow_tools = set(allow_tool_names)
        self._all_tools_cache: List[Dict] = []

    def refresh_all_tools(self) -> List[Dict]:
        """拉取MCP服务全部工具定义"""
        try:
            resp = requests.get(f"{self.base_url}/tools/list", timeout=30)
            resp.raise_for_status()
            self._all_tools_cache = resp.json()["tools"]
            return self._all_tools_cache
        except Exception as e:
            raise McpServerConnectError(f"获取MCP工具列表失败: {str(e)}") from e

    def get_agent_available_tools(self) -> List[Dict]:
        """过滤出当前Agent允许调用的工具，返回OpenAI tools格式"""
        if not self._all_tools_cache:
            self.refresh_all_tools()
        res = []
        for tool in self._all_tools_cache:
            if tool["function"]["name"] in self.allow_tools:
                res.append(tool)
        return res

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """远程调用MCP工具，返回工具执行文本结果"""
        payload = {
            "tool_name": tool_name,
            "arguments": arguments
        }
        try:
            resp = requests.post(f"{self.base_url}/tools/call", json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            return data["result"]
        except Exception as e:
            raise McpServerConnectError(f"调用工具 {tool_name} 失败: {str(e)}") from e
