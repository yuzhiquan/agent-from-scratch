# 第一篇：AI Agent 是什么？为什么选择 LangGraph？

> 本系列文章基于 [agents-from-scratch](https://github.com/langchain-ai/agents-from-scratch) 项目，带你从零开始理解并构建生产级别的 AI Agent。

---

## 1. 什么是 AI Agent？

先问你一个问题：你有没有遇到过这种情况——

> "我写了一段代码，它能调用 GPT，但每次都要我告诉它下一步做什么，感觉就是个高级计算器。"

这就是**普通 LLM 应用**和 **Agent** 的本质区别。

传统程序的执行路径是固定的：给个输入，跑一遍逻辑，吐出结果，完事。但 Agent 不一样，它能：

- **感知环境**：读一封邮件，理解发生了什么
- **自主决策**：判断"这封邮件需要回复吗？还是直接忽略？"
- **调用工具**：真的去发邮件、查日历、安排会议
- **迭代反馈**：看到工具执行结果，再决定下一步

一个接地气的类比：**Agent 就像一个刚入职的实习生**。你不用手把手告诉他每一步怎么做，只需要说"帮我处理今天的邮件"，他会自己判断哪些要回、怎么回、要不要约个会议——偶尔他也会做错，这时候你需要纠正他（Human-in-the-Loop，第四篇会讲）。

```
传统程序：
  输入 ──→ 固定逻辑 ──→ 输出
           （一次性，不循环）

AI Agent：
         ┌──────────────────────────────────────┐
         │                                      │
输入 ──→ 理解 ──→ LLM决策 ──→ 执行工具 ──→ 观察结果
                    ↑                          │
                    └──────────────────────────┘
                        （循环，直到任务完成）
```

---

## 2. 本项目：一个真实的智能邮件助手

这个系列不会只讲理论——我们会围绕一个**真实可运行的邮件助手**一步步展开。

这个邮件助手能做什么？假设你是 Lance，LangChain 的一名工程师，每天都要面对如下各种邮件：

| 邮件类型 | Agent 会怎么处理 |
|----------|-----------------|
| Alice 问了一个 API 文档的问题 | 自动起草专业回复 |
| 营销团队发的公司通讯简报 | 直接忽略，不浪费你的注意力 |
| 数据库维护通知 | 标记为"知悉"，不需要回复 |
| 合作方想约一个 45 分钟的税务电话 | 查日历、安排会议、发确认邮件——全自动 |

这就是这个项目在做的事。随着系列推进，我们会一步步给这个助手加上人工审核、记忆学习、真实 Gmail 集成等能力。

### 项目文件结构

```
agents-from-scratch/
├── src/email_assistant/
│   ├── langgraph_101.py              # 第一步：LangGraph 基础（52行）
│   ├── email_assistant.py            # 第二步：基础邮件助手
│   ├── email_assistant_hitl.py       # 第三步：加入人工审核
│   ├── email_assistant_hitl_memory.py # 第四步：加入记忆
│   └── email_assistant_hitl_memory_gmail.py  # 第五步：接真实 Gmail
│
├── notebooks/                        # 每个模块的 Jupyter 教学笔记
└── tests/                            # 16 封测试邮件 + 评估框架
```

**学习路径**：每篇文章对应一个递进层级，建议按顺序读。

```
Level 1  ──→  Level 2  ──→  Level 3  ──→  Level 4  ──→  Level 5
LangGraph     邮件分类       人工审核        持久记忆       真实 Gmail
基础          + 回复 Agent   (HITL)         + 学习         集成
```

---

## 3. 为什么选择 LangGraph？

市面上 Agent 框架不少，为什么用 LangGraph？简单说：**它足够透明、足够灵活、适合生产环境**。

### 把 Agent 画成一张图

LangGraph 的核心理念是：**用有向图来描述 Agent 的执行逻辑**。

```
     开始
      │
      ▼
  [分析邮件]
      │
      ├── "需要回复" ──→ [起草回复] ──→ [等待审核] ──→ 结束
      │
      ├── "只需知悉" ──→ 结束
      │
      └── "垃圾邮件" ──→ 结束
```

每个方框是一个**节点（Node）**，箭头是**边（Edge）**。当你用这种方式描述 Agent 时，整个执行流程一眼就能看懂，调试也容易得多——不像某些框架，Agent 的逻辑藏在层层抽象里，出了 bug 完全不知道从哪查起。

### 其他几个关键优势

| 特性 | 解决什么问题 |
|------|-------------|
| **内置状态管理** | 不用自己维护变量传递，State 自动流转 |
| **`interrupt()` 中断机制** | AI 做关键操作前暂停，等人类点头 |
| **Checkpointer** | Agent 状态随时保存/恢复，支持长时运行 |
| **Store（记忆存储）** | 跨对话的持久化记忆，实现"越用越好" |

---

## 4. 技术栈一览

```
┌─────────────────────────────────────┐
│         你的业务逻辑（本项目）          │
│  邮件分类 │ 回复生成 │ 日历管理        │
├─────────────────────────────────────┤
│         LangGraph（Agent 框架）       │
│  状态管理 │ 图执行  │ 中断/恢复        │
├─────────────────────────────────────┤
│         LangChain（LLM 工具链）       │
│  工具调用 │ 提示词  │ 结构化输出       │
├─────────────────────────────────────┤
│         OpenAI GPT-4.1（大脑）       │
├─────────────────────────────────────┤
│         LangSmith（可观测性/评估）    │
└─────────────────────────────────────┘
```

```toml
# pyproject.toml 核心依赖
langchain >= 1.0.0        # LLM 工具链
langchain-openai >= 1.0.0 # OpenAI 集成
langgraph >= 1.0.0        # Agent 框架
langsmith >= 0.4.37       # 监控与评估
```

---

## 5. 环境搭建（5分钟搞定）

### 方式一：uv（推荐，比 pip 快很多）

```bash
pip install uv
uv sync --extra dev
```

### 方式二：传统 pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 配置环境变量

创建 `.env` 文件：

```bash
# 必填
OPENAI_API_KEY=sk-...

# 强烈推荐填：配了才能在 LangSmith 上看到完整的 Agent 执行轨迹
LANGSMITH_API_KEY=ls__...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=agents-from-scratch
```

> 没有 LangSmith key 也能跑，但遇到问题时你会很想有它——它能让你像看回放一样，逐步查看 Agent 每一步做了什么。

---

## 6. 关键术语速查

在进入代码之前，先认识几个贯穿全系列的术语：

| 术语 | 一句话解释 | 生活类比 |
|------|------------|---------|
| **Node（节点）** | 执行一个具体步骤的 Python 函数 | 流水线上的一个工位 |
| **Edge（边）** | 决定下一步去哪个节点 | 工位间的传送带 |
| **State（状态）** | Agent 执行过程中传递的数据 | 工件上贴的工单 |
| **Tool（工具）** | Agent 能调用的外部能力 | 工位上的扳手/锤子 |
| **Graph（图）** | 完整的 Agent 工作流 | 整条流水线 |
| **Interrupt（中断）** | 暂停执行等待人类确认 | 质检员喊停流水线 |
| **Store（存储）** | 跨对话的持久化记忆 | 员工的工作笔记本 |

---

## 7. 系列文章导读

| 篇 | 主题 | 对应代码 |
|----|------|----------|
| **第一篇（本篇）** | 项目介绍与环境搭建 | — |
| [第二篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/02_langgraph_101.md) | LangGraph 核心概念 | [langgraph_101.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/langgraph_101.py) |
| [第三篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/03_email_assistant.md) | 邮件分类与回复 Agent | [email_assistant.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant.py) |
| [第四篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/04_hitl.md) | 人机协作（HITL） | [email_assistant_hitl.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant_hitl.py) |
| [第五篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/05_memory.md) | 记忆与自适应学习 | [email_assistant_hitl_memory.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant_hitl_memory.py) |
| [第六篇](https://github.com/yuzhiquan/agent-from-scratch/blob/main/06_evaluation.md) | 测试与评估 | [tests/](https://github.com/langchain-ai/agents-from-scratch/blob/main/tests/) |

---

准备好了吗？[开始第二篇 →](https://github.com/yuzhiquan/agent-from-scratch/blob/main/02_langgraph_101.md)
