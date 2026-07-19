# src/mcp_agent/exceptions.py
class McpAgentBaseError(Exception):
    """框架基础异常"""
    pass

class McpServerConnectError(McpAgentBaseError):
    """MCP服务连接失败"""
    pass

class ToolCallParseError(McpAgentBaseError):
    """模型工具调用解析失败"""
    pass

class SqliteStorageError(McpAgentBaseError):
    """SQLite本地存储操作异常"""
    pass

class LLMRequestError(McpAgentBaseError):
    """大模型接口请求异常"""
    pass

class TaskPauseError(McpAgentBaseError):
    """任务暂停/恢复操作异常"""
    pass

class ContextTrimError(McpAgentBaseError):
    """上下文裁剪异常"""
    pass