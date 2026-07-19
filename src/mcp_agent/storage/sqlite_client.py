# src/mcp_agent/storage/sqlite_client.py
import uuid
import random
import string
import sqlite3
from typing import List, Dict, Optional, Any
from pathlib import Path
from ..exceptions import SqliteStorageError

def generate_session_id() -> str:
    rand_str = ''.join(random.choices(string.ascii_letters + string.digits, k=16))
    uid = str(uuid.uuid4()).replace("-", "")
    return f"{rand_str}_{uid}"

class SqliteSessionStorage:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _get_conn(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_tables(self):
        create_session_table = """
        CREATE TABLE IF NOT EXISTS agent_session (
            session_id TEXT PRIMARY KEY,
            agent_name TEXT NOT NULL,
            create_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            update_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            task_desc TEXT,
            is_paused INTEGER DEFAULT 0
        );
        """
        create_msg_table = """
        CREATE TABLE IF NOT EXISTS agent_message (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('system','user','assistant','tool','dynamic_prompt')),
            content TEXT,
            tool_name TEXT,
            tool_call_id TEXT,
            create_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES agent_session(session_id) ON DELETE CASCADE
        );
        """
        trigger_update = """
        CREATE TRIGGER IF NOT EXISTS update_session_time
        AFTER UPDATE ON agent_session
        FOR EACH ROW
        BEGIN
            UPDATE agent_session SET update_time = CURRENT_TIMESTAMP WHERE session_id = OLD.session_id;
        END;
        """
        try:
            with self._get_conn() as conn:
                conn.execute(create_session_table)
                conn.execute(create_msg_table)
                conn.execute(trigger_update)
                cursor = conn.execute("PRAGMA table_info(agent_message);")
                cols = [row["name"] for row in cursor.fetchall()]
                if "tool_call_id" not in cols:
                    conn.execute("ALTER TABLE agent_message ADD COLUMN tool_call_id TEXT;")
        except Exception as e:
            raise SqliteStorageError(f"SQLite初始化数据表失败: {str(e)}") from e

    def create_session(self, session_id: str, agent_name: str, task_desc: str) -> None:
        sql = """
        INSERT INTO agent_session (session_id, agent_name, task_desc, is_paused)
        VALUES (?, ?, ?, 0)
        """
        try:
            with self._get_conn() as conn:
                conn.execute(sql, (session_id, agent_name, task_desc))
        except Exception as e:
            raise SqliteStorageError(f"创建会话失败: {str(e)}") from e

    def delete_session(self, session_id: str) -> int:
        sql = "DELETE FROM agent_session WHERE session_id = ?"
        try:
            with self._get_conn() as conn:
                cur = conn.execute(sql, (session_id,))
                return cur.rowcount
        except Exception as e:
            raise SqliteStorageError(f"删除会话失败: {str(e)}") from e

    def set_session_pause(self, session_id: str, paused: bool):
        val = 1 if paused else 0
        sql = "UPDATE agent_session SET is_paused=? WHERE session_id=?"
        with self._get_conn() as conn:
            conn.execute(sql, (val, session_id))

    def get_session_info(self, session_id: str) -> Optional[Dict]:
        sql = "SELECT * FROM agent_session WHERE session_id = ?"
        with self._get_conn() as conn:
            row = conn.execute(sql, (session_id,)).fetchone()
            return dict(row) if row else None

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_name: Optional[str] = None,
        tool_call_id: Optional[str] = None
    ):
        sql = """
        INSERT INTO agent_message (session_id, role, content, tool_name, tool_call_id)
        VALUES (?, ?, ?, ?, ?)
        """
        with self._get_conn() as conn:
            conn.execute(sql, (session_id, role, content, tool_name, tool_call_id))

    def list_messages(self, session_id: str) -> List[Dict]:
        sql = """
        SELECT id, role, content, tool_name, tool_call_id FROM agent_message
        WHERE session_id=? ORDER BY id ASC
        """
        with self._get_conn() as conn:
            rows = conn.execute(sql, (session_id,)).fetchall()
            return [dict(r) for r in rows]

    # 新增：分页读取最新N条消息，减少内存占用
    def list_latest_messages(self, session_id: str, limit: int) -> List[Dict]:
        sql = """
        SELECT id, role, content, tool_name, tool_call_id FROM agent_message
        WHERE session_id=? ORDER BY id DESC LIMIT ?
        """
        with self._get_conn() as conn:
            rows = conn.execute(sql, (session_id, limit)).fetchall()
            # 反转恢复时间正序
            return list(reversed([dict(r) for r in rows]))

    # 获取system单独提取，不用加载全量对话
    def get_system_prompt_msg(self, session_id: str) -> Optional[Dict]:
        sql = """
        SELECT id, role, content, tool_name, tool_call_id FROM agent_message
        WHERE session_id=? AND role='system' ORDER BY id ASC LIMIT 1
        """
        with self._get_conn() as conn:
            row = conn.execute(sql, (session_id,)).fetchone()
            return dict(row) if row else None

    def get_dynamic_prompt_text(self, session_id: str) -> List[str]:
        sql = """
        SELECT content FROM agent_message WHERE session_id=? AND role='dynamic_prompt'
        """
        with self._get_conn() as conn:
            rows = conn.execute(sql, (session_id,)).fetchall()
            return [r["content"] for r in rows]