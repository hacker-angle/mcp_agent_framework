# src/mcp_agent/core/agent_base.py
import json
import uuid
from typing import List, Dict, Optional, Any
from .llm_adapter import OpenAICompatibleLLM
from .mcp_client import McpHttpClient
from .context_manager import ContextTrimmer
from .task_runtime import TaskRuntime
from ..storage.sqlite_client import SqliteSessionStorage, generate_session_id
from ..exceptions import ToolCallParseError, McpAgentBaseError

class McpFreeAgent:
    def __init__(
        self,
        agent_name: str,
        system_prompt: str,
        llm: OpenAICompatibleLLM,
        mcp_client: McpHttpClient,
        storage: SqliteSessionStorage,
        max_context_tokens: int,
        enable_deep_thought: bool = False,
        deep_thought_prompt: str = "在回答前先进行深度思考，分步拆解问题，判断是否需要调用工具获取信息，再整合内容输出完整答案",
        session_id: Optional[str] = None,
        log_enable: bool = False
    ):
        self.log_enable = log_enable
        self.agent_name = agent_name
        self.base_system_prompt = system_prompt
        self.enable_deep_thought = enable_deep_thought
        self.deep_thought_prompt = deep_thought_prompt
        self.llm = llm
        self.mcp_client = mcp_client
        self.storage = storage
        self.max_ctx_tok = max_context_tokens
        self.trimmer = ContextTrimmer(model_name=llm.model, max_context_tokens=max_context_tokens)
        self.last_reasoning_content: Optional[str] = None

        self.system_prompt = self._build_full_system_prompt()

        if session_id is None:
            self.session_id = generate_session_id()
            self.storage.create_session(
                session_id=self.session_id,
                agent_name=self.agent_name,
                task_desc=""
            )
            self.storage.add_message(self.session_id, "system", self.system_prompt)
            if self.log_enable:
                print(f"[LOG] 新建会话 {self.session_id}，写入初始System提示词")
        else:
            self.session_id = session_id
            if self.log_enable:
                print(f"[LOG] 加载已有会话 {self.session_id}")

        self.runtime = TaskRuntime(storage=self.storage, session_id=self.session_id)

    def _build_full_system_prompt(self) -> str:
        prompt = self.base_system_prompt
        if self.enable_deep_thought:
            prompt += f"\n【深度思考规则】{self.deep_thought_prompt}"
        return prompt

    def toggle_deep_thought(self, enable: bool):
        self.enable_deep_thought = enable
        self.system_prompt = self._build_full_system_prompt()
        self.storage.add_message(self.session_id, "system", self.system_prompt)
        if self.log_enable:
            print(f"[LOG] 切换深度思考开关: {enable}，更新System提示词入库")

    def update_task_desc(self, desc: str):
        sql = "UPDATE agent_session SET task_desc=? WHERE session_id=?"
        with self.storage._get_conn() as conn:
            conn.execute(sql, (desc, self.session_id))
        if self.log_enable:
            print(f"[LOG] 更新任务描述: {desc}")

    def _build_api_message_list(self, raw_msg_list: List[Dict]) -> List[Dict]:
        output = []
        for msg in raw_msg_list:
            role = msg["role"]
            content = msg.get("content", "")
            tn = msg.get("tool_name")
            tcid = msg.get("tool_call_id")

            if role == "dynamic_prompt":
                continue
            if role == "assistant" and tn and tcid:
                try:
                    tool_call_data = json.loads(content)
                    tool_call_data["id"] = tcid
                    item = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [tool_call_data]
                    }
                    if self.last_reasoning_content and self.llm.vendor == "deepseek":
                        item["reasoning_content"] = self.last_reasoning_content
                    output.append(item)
                except Exception as e:
                    if self.log_enable:
                        print(f"[WARN] 解析tool_call失败: {e}, raw={content[:200]}")
                    output.append({"role": role, "content": content})
            elif role == "tool" and tcid:
                output.append({
                    "role": "tool",
                    "tool_call_id": tcid,
                    "name": tn,
                    "content": content
                })
            else:
                item = {"role": role, "content": content}
                if self.last_reasoning_content and self.llm.vendor == "deepseek":
                    item["reasoning_content"] = self.last_reasoning_content
                output.append(item)
        return output

    def _remove_trailing_orphan_tool(self, msg_list: List[Dict]) -> List[Dict]:
        if not msg_list:
            return msg_list
        res = msg_list.copy()
        while res and res[-1]["role"] == "tool":
            prev_idx = len(res) - 2
            if prev_idx < 0 or "tool_calls" not in res[prev_idx]:
                if self.log_enable:
                    print(f"[LOG] 移除末尾孤立tool消息，避免接口400报错")
                res.pop()
            else:
                break
        return res

    def get_full_context(self) -> List[Dict]:
        raw_msgs = self.storage.list_messages(self.session_id)
        dynamic_texts = self.storage.get_dynamic_prompt_text(self.session_id)
        api_msgs = self._build_api_message_list(raw_msgs)

        if dynamic_texts and api_msgs and api_msgs[0]["role"] == "system":
            append_txt = "\n【人工修正提示】：" + "\n".join(dynamic_texts)
            api_msgs[0]["content"] += append_txt
        return api_msgs

    def run_step(self, user_input: str) -> str:
        if self.runtime.is_paused():
            raise McpAgentBaseError("任务已暂停，请调用 runtime.resume_task() 恢复后再执行")

        user_input = user_input.strip()
        if self.log_enable:
            print(f"\n===== [LOG] run_step 启动，用户输入：{user_input if user_input else '空(工具结果汇总推理)'} =====")

        if not user_input:
            full_ctx = self.get_full_context()
            safe_ctx = self._remove_trailing_orphan_tool(full_ctx)
            trimmed_ctx = self.trimmer.trim_context(safe_ctx)
            tools = self.mcp_client.get_agent_available_tools()

            if self.log_enable:
                print(f"[LOG] 本轮推理报文总条数: {len(trimmed_ctx)}")
                for idx, m in enumerate(trimmed_ctx):
                    if m["role"] == "tool":
                        print(f"  Msg{idx} [tool] call_id={m.get('tool_call_id')}")
                    elif "tool_calls" in m:
                        print(f"  Msg{idx} [assistant] 携带tool_calls reasoning={bool(m.get('reasoning_content'))}")
                    else:
                        print(f"  Msg{idx} [{m['role']}] content_len={len(m.get('content',''))} reasoning={bool(m.get('reasoning_content'))}")

            resp, reasoning = self.llm.chat_completion(messages=trimmed_ctx, tools=tools)
            self.last_reasoning_content = reasoning
            msg = resp["choices"][0]["message"]
            if "tool_calls" not in msg or not msg["tool_calls"]:
                ans = msg["content"]
                self.storage.add_message(self.session_id, "assistant", ans)
                if self.log_enable:
                    print(f"[LOG] 无工具调用，输出最终回答")
                return ans

        if self.log_enable:
            print(f"[LOG] 写入用户消息入库：{user_input[:100]}")
        self.storage.add_message(self.session_id, "user", user_input)
        full_ctx = self.get_full_context()
        safe_ctx = self._remove_trailing_orphan_tool(full_ctx)
        trimmed_ctx = self.trimmer.trim_context(safe_ctx)
        tools = self.mcp_client.get_agent_available_tools()

        if self.log_enable:
            print(f"[LOG] 发起LLM请求，裁剪后消息总数: {len(trimmed_ctx)}")
        resp, reasoning = self.llm.chat_completion(messages=trimmed_ctx, tools=tools)
        self.last_reasoning_content = reasoning
        msg = resp["choices"][0]["message"]

        if "tool_calls" in msg and msg["tool_calls"]:
            if self.log_enable:
                print(f"[LOG] LLM返回 {len(msg['tool_calls'])} 个工具调用")
            for tool_call in msg["tool_calls"]:
                call_id = tool_call.get("id", f"call_{uuid.uuid4().hex[:16]}")
                tool_call["id"] = call_id
                func = tool_call["function"]
                tool_name = func["name"]
                try:
                    args = json.loads(func["arguments"])
                except json.JSONDecodeError as e:
                    raise ToolCallParseError(f"工具参数解析失败: {str(e)}") from e

                if self.log_enable:
                    print(f"[LOG] 执行工具 {tool_name}, 参数: {args}")
                tool_result = self.mcp_client.call_tool(tool_name, args)
                if self.log_enable:
                    print(f"[LOG] 工具执行完成，返回长度: {len(tool_result)}")

                self.storage.add_message(
                    session_id=self.session_id,
                    role="assistant",
                    content=json.dumps(tool_call, ensure_ascii=False),
                    tool_name=tool_name,
                    tool_call_id=call_id
                )
                self.storage.add_message(
                    session_id=self.session_id,
                    role="tool",
                    content=tool_result,
                    tool_name=tool_name,
                    tool_call_id=call_id
                )
                if self.log_enable:
                    print(f"[LOG] assistant tool_call + tool 返回结果已入库，call_id={call_id}")
            if self.log_enable:
                print(f"[LOG] 工具执行完毕，递归发起新一轮推理")
            return self.run_step(user_input="")
        else:
            ans = msg["content"]
            self.storage.add_message(self.session_id, "assistant", ans)
            if self.log_enable:
                print(f"[LOG] 无工具调用，返回最终回答")
            return ans