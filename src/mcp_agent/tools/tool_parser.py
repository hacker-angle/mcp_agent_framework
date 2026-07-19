# src/mcp_agent/tools/tool_parser.py
from typing import Dict, Any

def format_tool_result(tool_name: str, raw_result: str) -> str:
    """标准化工具返回结果格式，统一交付LLM解析"""
    return f"""【工具 {tool_name} 返回结果】
{raw_result}
"""

def validate_tool_arguments(schema: Dict[str, Any], args: Dict[str, Any]) -> tuple[bool, str]:
    """简易工具入参校验，检查必填字段"""
    required = schema.get("required", [])
    missing = []
    for key in required:
        if key not in args:
            missing.append(key)
    if missing:
        return False, f"缺失必填参数: {','.join(missing)}"
    return True, ""
