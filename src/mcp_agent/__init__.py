# src/mcp_agent/__init__.py
__version__ = "0.1.0"

from .core.agent_base import McpFreeAgent
from .core.task_runtime import TaskRuntime
# 替换MySQL存储为SQLite
from .storage.sqlite_client import SqliteSessionStorage, generate_session_id
from .core.mcp_client import McpHttpClient
from .core.llm_adapter import OpenAICompatibleLLM
from .core.context_manager import ContextTrimmer

__all__ = [
    "McpFreeAgent",
    "TaskRuntime",
    "SqliteSessionStorage",
    "McpHttpClient",
    "OpenAICompatibleLLM",
    "ContextTrimmer",
    "generate_session_id"
]