# MCP Agent Framework ｜ 自主Agent开发框架

## 中文文档

### 框架介绍

基于MCP协议 \+ OpenAI格式兼容大模型的自主Agent开发框架

### 核心特性

- **Agent自主决策**：自动判断是否调用MCP工具循环执行任务

- **动态Token上下文裁剪**：自动删减老旧对话，节约token提升推理速度

- **多工具权限隔离**：单个Agent仅能使用指定MCP服务内的工具

- **任务运行控制**：支持暂停任务、插入人工动态修正提示、恢复执行

- **SQLite本地持久化**：内置自动建库建表，无需额外数据库服务，随机唯一session\_id，支持手动删除会话

- **极简工具对接**：轻松简易定义对接mcp工具

### 环境依赖

Python \>=3\.10

```bash
pip install -r requirements.txt
# 本地安装框架包
pip install .
```

### Demo 使用教程

1. 需要先运行 download\_model\.py 下载模型 all\-MiniLM\-L6\-v2 到 models 目录内

2. 运行 demos 里面的 server\.py 挂后台作为 mcp server

3. 再运行 demo\_agent\.py 进行 agent 功能体验

---

## English Documentation

### Framework Introduction

An autonomous Agent development framework based on MCP protocol and OpenAI\-compatible large language model format\.

### Core Features

- **Agent Autonomous Decision\-Making**: Automatically determine whether to call MCP tools to execute tasks cyclically

- **Dynamic Token Context Truncation**: Automatically delete outdated conversations to save tokens and improve inference speed

- **Multi\-tool Permission Isolation**: A single Agent can only use tools within the specified MCP service

- **Task Operation Control**: Support task suspension, manual dynamic prompt correction insertion and task resumption

- **SQLite Local Persistence**: Built\-in automatic database and table creation, no additional database service required, with unique random session\_id and manual session deletion support

- **Simplified MCP Tool Integration**: Easily define and connect MCP tools

### Environment Requirements

Python \>=3\.10

```bash
pip install -r requirements.txt
# Install framework package locally
pip install .
```

### Demo Usage Guide

1. Run download\_model\.py first to download the all\-MiniLM\-L6\-v2 model to the models directory

2. Run server\.py in the demos folder in the background as the MCP server

3. Run demo\_agent\.py to experience the Agent functions

