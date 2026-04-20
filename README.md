# Agent 开发系列教程

> 基于 [agents-from-scratch](https://github.com/langchain-ai/agents-from-scratch) 项目，面向初学者的 AI Agent 开发完整指南。

---

## 学习路径

本系列共 6 篇文章，沿着从简单到复杂的路径，带你逐步掌握 AI Agent 开发的核心技术。

```
第一篇：介绍与环境搭建
    ↓
第二篇：LangGraph 核心概念
    ↓
第三篇：基础邮件助手（分类 + 回复）
    ↓
第四篇：人机协作（HITL）
    ↓
第五篇：记忆与自适应学习
    ↓
第六篇：测试与评估
```

---

## 文章列表

| 篇 | 标题 | 核心内容 | 对应代码 |
|----|------|----------|----------|
| [第一篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/01_introduction.md) | AI Agent 是什么？为什么选择 LangGraph？ | 项目概览、技术栈、环境搭建 | — |
| [第二篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/02_langgraph_101.md) | LangGraph 核心概念 | Node、Edge、State、Tool、Graph | [langgraph_101.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/langgraph_101.py) |
| [第三篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/03_email_assistant.md) | 邮件分类与回复 Agent | 双层架构、工具调用循环、Done 终止信号 | [email_assistant.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant.py) |
| [第四篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/04_hitl.md) | 人机协作（HITL） | interrupt()、暂停/恢复、4 种用户响应 | [email_assistant_hitl.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant_hitl.py) |
| [第五篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/05_memory.md) | 记忆与自适应学习 | LangGraph Store、增量更新、3 类记忆 | [email_assistant_hitl_memory.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant_hitl_memory.py) |
| [第六篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/06_evaluation.md) | 测试与评估 | 工具调用验证、LLM-as-Judge、LangSmith | [tests/](https://github.com/langchain-ai/agents-from-scratch/blob/main/tests/) |

---

## 快速开始

```bash
# 安装依赖
pip install uv && uv sync --extra dev

# 配置环境变量（复制后填入自己的 key）
cp .env.example .env

# 跑一下最简单的例子
python -c "
from email_assistant.langgraph_101 import app
result = app.invoke({'messages': [{'role': 'user', 'content': '给 test@example.com 发一封测试邮件'}]})
print(result['messages'][-1].content)
"
```

---

## 项目架构

```
src/email_assistant/
├── langgraph_101.py                      # 入门示例（52行）
├── email_assistant.py                    # 基础版（分类 + 回复）
├── email_assistant_hitl.py               # HITL 版（加入人工审核）
├── email_assistant_hitl_memory.py        # 记忆版（越用越好）
├── email_assistant_hitl_memory_gmail.py  # Gmail 真实集成
├── schemas.py                            # 数据模型
├── prompts.py                            # 提示词
├── utils.py                              # 工具函数
├── tools/                                # 工具实现
└── eval/                                 # 评估框架
```

---

## 覆盖的核心技术

- **LangGraph**：图状态机、节点、边、条件路由、子图
- **工具调用**：`@tool` 装饰器、结构化输出、工具循环
- **Human-in-the-Loop**：`interrupt()`、Checkpointer、恢复执行
- **记忆系统**：LangGraph Store、增量更新、多命名空间
- **Agent 评估**：LLM-as-Judge、工具验证、LangSmith 集成
