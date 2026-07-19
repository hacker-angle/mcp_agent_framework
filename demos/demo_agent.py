# demos/demo_agent.py
import yaml
from mcp_agent import (
    McpFreeAgent,
    SqliteSessionStorage,
    McpHttpClient,
    OpenAICompatibleLLM
)

def main():
    # 加载本地demo配置
    with open("config_demo.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    llm_cfg = cfg["llm"]
    agent_cfg = cfg["agent_default"]
    log_switch = cfg.get("log_enable", False)

    # 初始化LLM适配器，传入日志开关
    llm = OpenAICompatibleLLM(
        api_base=llm_cfg["api_base"],
        api_key=llm_cfg["api_key"],
        model_name=llm_cfg["model_name"],
        vendor=llm_cfg["vendor"],
        temperature=llm_cfg["temperature"],
        max_tokens=llm_cfg["max_tokens"],
        top_p=llm_cfg["top_p"],
        log_enable=log_switch
    )

    # SQLite本地会话存储（自动创建库、表）
    db_storage = SqliteSessionStorage(db_path=cfg["sqlite"]["db_path"])

    # MCP客户端，限定仅可使用web_search、vector_search两个工具
    mcp_client = McpHttpClient(
        mcp_server_url=cfg["mcp_server"]["url"],
        allow_tool_names=["web_search", "vector_search"]
    )

    # 创建自主Agent，传入日志开关
    agent = McpFreeAgent(
        agent_name="knowledge_research_agent",
        system_prompt="你是专业知识研究Agent，遇到未知信息优先调用联网搜索工具，私有知识调用向量检索工具，自动循环调用工具直到问题完整解决，最后输出完整总结回答。",
        llm=llm,
        mcp_client=mcp_client,
        storage=db_storage,
        max_context_tokens=agent_cfg["max_context_tokens"],
        enable_deep_thought=agent_cfg["enable_deep_thought"],
        deep_thought_prompt=agent_cfg["deep_thought_prompt"],
        log_enable=log_switch
    )
    print(f"创建会话成功，SessionID: {agent.session_id}")
    print(f"当前深度思考开关状态: {agent.enable_deep_thought}")
    agent.update_task_desc("查询2026年AI行业与MCP工具框架相关内容")

    # 演示动态关闭深度思考
    # agent.toggle_deep_thought(False)
    # print("已关闭深度思考模式")

    # 1. 正常执行任务
    print("=====第一轮任务执行=====")
    answer1 = agent.run_step("介绍MCP协议以及2026轻量化AI应用发展")
    print("Agent输出：\n", answer1)

    # 2. 演示暂停任务 + 插入动态人工提词
    print("\n=====暂停任务，插入人工修正提示=====")
    agent.runtime.pause_task()
    agent.runtime.inject_dynamic_prompt("后续回答精简内容，分点罗列，优先结合CPU向量数据库落地场景")
    print("已插入动态修正提示，恢复运行")
    agent.runtime.resume_task()

    # 3. 恢复继续执行
    print("\n=====恢复任务继续提问=====")
    answer2 = agent.run_step("结合向量本地部署优化方案总结")
    print("Agent输出：\n", answer2)

if __name__ == "__main__":
    main()