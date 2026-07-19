# src/mcp_agent/core/task_runtime.py
from typing import Optional, Dict
# 替换为SQLite存储
from ..storage.sqlite_client import SqliteSessionStorage
from ..exceptions import TaskPauseError

class TaskRuntime:
    def __init__(self, storage: SqliteSessionStorage, session_id: str):
        self.storage = storage
        self.session_id = session_id

    def pause_task(self):
        """暂停当前任务，标记数据库状态"""
        info = self.storage.get_session_info(self.session_id)
        if not info:
            raise TaskPauseError("会话不存在，无法暂停")
        self.storage.set_session_pause(self.session_id, paused=True)

    def resume_task(self):
        """恢复任务运行"""
        info = self.storage.get_session_info(self.session_id)
        if not info:
            raise TaskPauseError("会话不存在，无法恢复")
        self.storage.set_session_pause(self.session_id, paused=False)

    def inject_dynamic_prompt(self, prompt_text: str):
        """暂停状态下插入人工动态修正提词，存入特殊role消息"""
        self.storage.add_message(
            session_id=self.session_id,
            role="dynamic_prompt",
            content=prompt_text,
            tool_name=None
        )

    def is_paused(self) -> bool:
        info = self.storage.get_session_info(self.session_id)
        if not info:
            return False
        return bool(info["is_paused"])