CREATE DATABASE IF NOT EXISTS mcp_agent_db DEFAULT CHARSET utf8mb4;
USE mcp_agent_db;
-- 执行建表语句
-- 会话主表：存储单次任务会话基础信息
CREATE TABLE IF NOT EXISTS agent_session (
    session_id VARCHAR(128) PRIMARY KEY COMMENT '随机唯一会话ID',
    agent_name VARCHAR(64) NOT NULL COMMENT 'Agent名称',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP,
    update_time DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    task_desc TEXT COMMENT '当前任务描述',
    is_paused TINYINT DEFAULT 0 COMMENT '0运行中 1已暂停'
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 对话消息表：存储会话完整上下文
CREATE TABLE IF NOT EXISTS agent_message (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id VARCHAR(128) NOT NULL,
    role ENUM('system','user','assistant','tool','dynamic_prompt') NOT NULL,
    content LONGTEXT,
    tool_name VARCHAR(128) NULL COMMENT '工具名称，tool类型消息专用',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES agent_session(session_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
