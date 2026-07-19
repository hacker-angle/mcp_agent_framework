# src/mcp_agent/core/llm_adapter.py
import requests
import json
from typing import List, Dict, Optional, Any, Tuple
from ..exceptions import LLMRequestError

class OpenAICompatibleLLM:
    # 支持厂商枚举，自动适配参数差异
    VENDOR_MAP = {
        "openai": {"support_tools": True, "drop_params": []},
        "deepseek": {"support_tools": True, "drop_params": []},
        "kimi": {"support_tools": True, "drop_params": []},
        "claude": {"support_tools": False, "drop_params": ["top_p"]},
        "qwen": {"support_tools": True, "drop_params": []},
        "glm": {"support_tools": True, "drop_params": []}
    }

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model_name: str,
        vendor: str = "openai",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        log_enable: bool = False
    ):
        self.log_enable = log_enable
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model_name
        self.vendor = vendor.lower() if vendor else "openai"
        # 默认兜底参数
        self.temperature = temperature if temperature is not None else 0.7
        self.max_tokens = max_tokens if max_tokens is not None else 8192
        self.top_p = top_p if top_p is not None else 0.9
        self.max_continue_round = 2

        # 厂商特性
        self.vendor_conf = self.VENDOR_MAP.get(self.vendor, self.VENDOR_MAP["openai"])
        if self.log_enable:
            print(f"[LLM LOG] 初始化模型 {self.model}, 厂商={self.vendor}, 接口地址={self.api_base}, max_output_tokens={self.max_tokens}")

    def _clean_messages(self, messages: List[Dict]) -> List[Dict]:
        """过滤空content消息，避免400报错"""
        clean = []
        for msg in messages:
            content = str(msg.get("content", "")).strip()
            if content == "" and msg["role"] in ("user", "assistant") and "tool_calls" not in msg:
                continue
            new_msg = msg.copy()
            new_msg["content"] = content
            clean.append(new_msg)
        return clean

    def _build_payload(self, messages: List[Dict], tools: Optional[List[Dict]] = None) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": self._clean_messages(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p
        }

        # 移除当前厂商不支持的参数
        for drop_key in self.vendor_conf["drop_params"]:
            payload.pop(drop_key, None)

        # 工具逻辑适配
        use_tools = self.vendor_conf["support_tools"] and tools and len(tools) > 0
        if use_tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        return payload

    def _single_request(self, messages, tools) -> Tuple[Dict, Optional[str]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = self._build_payload(messages, tools)
        if self.log_enable:
            print(f"[LLM LOG] 构造请求payload: messages={len(payload['messages'])}条, tools={len(tools) if tools else 0}个")

        try:
            resp = requests.post(
                url=f"{self.api_base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=120
            )
            if resp.status_code >= 400:
                err_text = resp.text
                if self.log_enable:
                    print(f"[LLM ERROR] 接口返回错误码 {resp.status_code}, 完整返回体: {err_text}")
                raise requests.exceptions.HTTPError(f"Status:{resp.status_code}, Response:{err_text}", response=resp)
            resp.raise_for_status()
            resp_json = resp.json()
            if self.log_enable:
                print(f"[LLM LOG] 请求成功，返回choices数量: {len(resp_json.get('choices', []))}")

            reasoning_content = None
            # 提取deepseek专属推理内容
            if self.vendor == "deepseek":
                msg = resp_json["choices"][0]["message"]
                if "reasoning_content" in msg:
                    reasoning_content = msg["reasoning_content"]
                    if self.log_enable:
                        print(f"[LLM LOG] 捕获DeepSeek推理内容，长度:{len(reasoning_content)}")
            return resp_json, reasoning_content
        except requests.exceptions.RequestException as e:
            raise LLMRequestError(f"LLM接口请求失败: {str(e)}") from e
        except json.JSONDecodeError as e:
            raise LLMRequestError(f"LLM返回非JSON数据: {str(e)}") from e

    def chat_completion(self, messages: List[Dict], tools: Optional[List[Dict]] = None) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        自动检测截断并续写，返回 (完整合并响应, reasoning_content)
        """
        current_msgs = messages.copy()
        total_content = ""
        final_reasoning = None
        continue_round = 0

        while continue_round <= self.max_continue_round:
            resp, reasoning = self._single_request(current_msgs, tools)
            choice = resp["choices"][0]
            finish_reason = choice["finish_reason"]
            msg = choice["message"]

            if reasoning:
                final_reasoning = reasoning

            total_content += msg.get("content", "")

            if finish_reason != "length":
                msg["content"] = total_content
                resp["choices"][0]["message"] = msg
                return resp, final_reasoning

            continue_round += 1
            if self.log_enable:
                print(f"[LLM LOG] 输出被max_tokens截断，进行第{continue_round}轮续写")
            current_msgs.append({"role": "assistant", "content": total_content})
            current_msgs.append({"role": "user", "content": "上文内容未写完，请不要重复前面内容，直接从结尾继续完成剩余总结，输出完整收尾段落"})
            tools = None

        choice["message"]["content"] = total_content
        resp["choices"][0]["message"] = choice
        if self.log_enable:
            print(f"[LLM WARN] 达到最大续写次数{self.max_continue_round}，返回当前拼接内容")
        return resp, final_reasoning