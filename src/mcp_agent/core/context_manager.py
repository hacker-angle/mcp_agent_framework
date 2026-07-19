# src/mcp_agent/core/context_manager.py
from typing import List, Dict, Tuple
import tiktoken
from ..exceptions import ContextTrimError

class ContextTrimmer:
    def __init__(self, model_name: str, max_context_tokens: int):
        self.max_tokens = max_context_tokens
        try:
            self.enc = tiktoken.encoding_for_model(model_name)
        except KeyError:
            self.enc = tiktoken.get_encoding("cl100k_base")

    def count_text_tokens(self, text) -> int:
        if text is None or not isinstance(text, str):
            text = ""
        return len(self.enc.encode(text))

    def count_msg_total(self, msg: Dict) -> int:
        cnt = self.count_text_tokens(msg.get("content", ""))
        cnt += 4
        # tool_calls字段额外增加token开销
        if "tool_calls" in msg:
            cnt += self.count_text_tokens(str(msg["tool_calls"]))
        return cnt

    def count_batch_tokens(self, msg_list: List[Dict]) -> int:
        total = 0
        for m in msg_list:
            total += self.count_msg_total(m)
        return total

    def split_conversation_blocks(self, messages: List[Dict]) -> List[List[Dict]]:
        """
        把对话切分「完整对话块」，保证tool与assistant不拆分
        块规则：
        1. system单独一块
        2. user -> assistant(普通) 为一块
        3. user -> assistant(tool_calls) -> tool 整套为一块
        """
        blocks = []
        if not messages:
            return blocks
        # 分离system
        if messages[0]["role"] == "system":
            blocks.append([messages[0]])
            chat_msgs = messages[1:]
        else:
            chat_msgs = messages

        idx = 0
        while idx < len(chat_msgs):
            cur_block = []
            # user起始
            if chat_msgs[idx]["role"] == "user":
                cur_block.append(chat_msgs[idx])
                idx += 1
                # 下一条assistant
                if idx < len(chat_msgs) and chat_msgs[idx]["role"] == "assistant":
                    cur_block.append(chat_msgs[idx])
                    # 如果assistant带tool_calls，后续全部tool都归入本块
                    if "tool_calls" in chat_msgs[idx]:
                        idx += 1
                        while idx < len(chat_msgs) and chat_msgs[idx]["role"] == "tool":
                            cur_block.append(chat_msgs[idx])
                            idx += 1
                    else:
                        idx += 1
                blocks.append(cur_block)
            else:
                # 非法孤立消息直接丢弃（根源报错来源）
                idx += 1
        return blocks

    def rebuild_messages_from_blocks(self, block_list: List[List[Dict]]) -> List[Dict]:
        flat = []
        for b in block_list:
            flat.extend(b)
        return flat

    def trim_context(self, messages: List[Dict]) -> List[Dict]:
        """块级裁剪，绝不拆分assistant+tool配对，杜绝孤立tool消息"""
        if not messages:
            return []
        total_tok = self.count_batch_tokens(messages)
        if total_tok <= self.max_tokens:
            return messages.copy()

        blocks = self.split_conversation_blocks(messages)
        # system块永久保留
        system_block = None
        chat_blocks = []
        if blocks and blocks[0][0]["role"] == "system":
            system_block = blocks.pop(0)
            chat_blocks = blocks
        else:
            chat_blocks = blocks

        # 从最旧的对话块依次删除，直到token达标
        while len(chat_blocks) > 0:
            temp_blocks = chat_blocks.copy()
            current_flat = self.rebuild_messages_from_blocks([system_block] + temp_blocks if system_block else temp_blocks)
            current_tok = self.count_batch_tokens(current_flat)
            if current_tok <= self.max_tokens:
                break
            # 删除最旧一块
            temp_blocks.pop(0)
            chat_blocks = temp_blocks

        final_blocks = []
        if system_block:
            final_blocks.append(system_block)
        final_blocks.extend(chat_blocks)
        final_msgs = self.rebuild_messages_from_blocks(final_blocks)

        if self.count_batch_tokens(final_msgs) > self.max_tokens:
            raise ContextTrimError("裁剪后上下文仍超出token上限，请调大max_context_tokens")
        return final_msgs