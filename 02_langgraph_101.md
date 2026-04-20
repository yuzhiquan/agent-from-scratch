# 第二篇：LangGraph 核心概念——从零理解 Agent 框架

> 对应源文件：[src/email_assistant/langgraph_101.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/langgraph_101.py)

---

## 1. 先看代码，再谈概念

很多教程喜欢先讲一大堆理论，等你读完眼皮都打架了才给你看代码。这里反着来——**先把完整代码甩出来**，再逐行拆解。

`langgraph_101.py` 只有 52 行，是整个项目的"Hello World"：

```python
from typing import Literal
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.graph import MessagesState, StateGraph, END, START
from dotenv import load_dotenv

load_dotenv(".env")

# 1. 定义工具
@tool
def write_email(to: str, subject: str, content: str) -> str:
    """Write and send an email."""
    return f"Email sent to {to} with subject '{subject}' and content: {content}"

# 2. 初始化 LLM 并绑定工具
llm = init_chat_model("openai:gpt-4.1", temperature=0)
model_with_tools = llm.bind_tools([write_email], tool_choice="any")

# 3. 定义节点函数
def call_llm(state: MessagesState) -> MessagesState:
    """Run LLM"""
    output = model_with_tools.invoke(state["messages"])
    return {"messages": [output]}

def run_tool(state: MessagesState) -> MessagesState:
    """Performs the tool call"""
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        observation = write_email.invoke(tool_call["args"])
        result.append({"role": "tool", "content": observation, "tool_call_id": tool_call["id"]})
    return {"messages": result}

# 4. 定义条件边函数
def should_continue(state: MessagesState) -> Literal["run_tool", "__end__"]:
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "run_tool"
    return END

# 5. 构建图
workflow = StateGraph(MessagesState)
workflow.add_node("call_llm", call_llm)
workflow.add_node("run_tool", run_tool)
workflow.add_edge(START, "call_llm")
workflow.add_conditional_edges("call_llm", should_continue, {"run_tool": "run_tool", END: END})
workflow.add_edge("run_tool", END)

app = workflow.compile()
```

好，52 行，5 个关键概念全在里面了。接下来一个一个拆。

---

## 2. 核心概念一：State（状态）

**State 就是 Agent 的"便利贴"**，记录着"我目前知道什么、做了什么"。

想象你正在做一道菜（完成一个任务），便利贴上记着：
- 用户说要炒什么菜
- 我刚刚查了冰箱发现有这些食材
- 我刚才炒了一半，还差最后一步

整个做菜过程，这张便利贴一直在更新，每个步骤都能看到它、修改它。

在代码里，这张"便利贴"就是 `MessagesState`，它内置了一个 `messages` 列表：

```python
from langgraph.graph import MessagesState

# MessagesState 帮你管好消息列表，新消息自动追加（不会覆盖）
# 不需要自己维护，直接用就行
```

随着 Agent 执行，State 会像这样演化：

```
初始状态:  { messages: ["用户: 帮我发封邮件给老板"] }
           │
     call_llm 执行后：LLM 决定要调用 write_email
           │
中间状态:  { messages: ["用户: ...", "AI: 好的，我来调用write_email(...)"] }
           │
     run_tool 执行后：工具跑完了，把结果塞回来
           │
最终状态:  { messages: ["用户: ...", "AI: ...", "工具: 邮件已发送！"] }
```

### 一个容易踩的坑

节点函数不需要返回完整状态，**只返回你改了什么**：

```python
def call_llm(state: MessagesState):
    output = model_with_tools.invoke(state["messages"])
    return {"messages": [output]}  # ← 只返回新增的消息，不是整个 state
    # LangGraph 会自动把它追加到原有 messages 后面
```

如果你写成 `state["messages"] = [output]`，会把之前所有消息都清空——这是初学者很常见的错误。

---

## 3. 核心概念二：Node（节点）

**节点就是一个普通的 Python 函数**，没有任何神奇之处，进来一个 State，出去一个更新。

```python
def call_llm(state: MessagesState) -> MessagesState:
    """节点：让 LLM 看看当前状态，决定下一步"""
    output = model_with_tools.invoke(state["messages"])
    return {"messages": [output]}

def run_tool(state: MessagesState) -> MessagesState:
    """节点：把 LLM 要调用的工具真正跑一遍"""
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        observation = write_email.invoke(tool_call["args"])
        result.append({
            "role": "tool",
            "content": observation,
            "tool_call_id": tool_call["id"]
        })
    return {"messages": result}
```

类比一下：如果 Agent 是一条流水线，节点就是流水线上的各个**工位**：
- `call_llm` 工位：负责"动脑"，看情况决策
- `run_tool` 工位：负责"动手"，把决策执行出来

工位之间的物料（State）在传送带上流转。

---

## 4. 核心概念三：Edge（边）

边决定了"工位之间的传送带怎么连"。有两种：

### 普通边——一根死路

```python
workflow.add_edge(START, "call_llm")   # 启动后直接去 call_llm，没得商量
workflow.add_edge("run_tool", END)     # run_tool 跑完就结束，也没得商量
```

### 条件边——路口有个红绿灯

```python
def should_continue(state: MessagesState) -> Literal["run_tool", "__end__"]:
    """看 LLM 有没有要调用的工具，决定去哪"""
    last_message = state["messages"][-1]
    if last_message.tool_calls:   # LLM 说"我要调用工具"
        return "run_tool"
    return END                    # LLM 说"我搞定了，不用工具"

workflow.add_conditional_edges(
    "call_llm",          # 从 call_llm 出发时，在路口判断
    should_continue,     # 用这个函数当红绿灯
    {
        "run_tool": "run_tool",  # 绿灯 → 去 run_tool
        END: END                 # 红灯 → 回家（结束）
    }
)
```

---

## 5. 完整流程一图看懂

```
START
  │
  ▼
┌─────────────┐
│  call_llm   │  ← LLM 思考："用户让我发邮件，那我要调用 write_email"
└─────────────┘
      │
      ├── 有 tool_calls ──→ ┌─────────────┐
      │                     │  run_tool   │  ← 真正执行 write_email(...)
      │                     └─────────────┘
      │                           │
      │                           ▼
      │                          END
      │
      └── 没有 tool_calls ──→ END（直接回答，不需要工具）
```

这个简单版本里，工具执行完就直接结束。在后面的完整邮件助手里，工具执行完会**再次回到 LLM**，让它继续决策，形成一个循环——直到 LLM 主动说"完工了"。

---

## 6. 核心概念四：Tool（工具）

工具是 Agent 的"手"——没有工具，LLM 只能动口不能动手（只会聊天，不能做事）。

定义工具只需要一个装饰器：

```python
from langchain.tools import tool

@tool
def write_email(to: str, subject: str, content: str) -> str:
    """Write and send an email."""
    # ↑ 这段 docstring 非常重要！LLM 靠读这个来理解这个工具是干什么的
    # 写得越清楚，LLM 用得越准
    return f"Email sent to {to} with subject '{subject}'"
```

> **小技巧**：工具的 docstring 就是写给 LLM 的"说明书"。描述越具体，LLM 选用工具时越准确。如果你的工具一直被误用，先检查 docstring 是不是写得太模糊。

然后把工具"交给" LLM：

```python
model_with_tools = llm.bind_tools(
    [write_email],     # 可用工具清单
    tool_choice="any"  # "any" = 必须选一个工具调用（不能偷懒直接回话）
)
```

`tool_choice` 三种模式：

| 值 | 含义 | 什么时候用 |
|----|------|-----------|
| `"any"` | 必须调用工具，随便选哪个 | 你确定这步就是要执行操作 |
| `"auto"` | LLM 自己决定要不要用工具 | 有些输入需要工具，有些不需要 |
| `"required"` | 同 `"any"` | 略 |

---

## 7. 核心概念五：编译——把图"激活"

搭好节点和边之后，还差最后一步——编译。

```python
# 先搭架子
workflow = StateGraph(MessagesState)
workflow.add_node("call_llm", call_llm)
workflow.add_node("run_tool", run_tool)
workflow.add_edge(START, "call_llm")
workflow.add_conditional_edges("call_llm", should_continue, {...})
workflow.add_edge("run_tool", END)

# 编译：把架子变成可以跑的东西
app = workflow.compile()
```

编译这个步骤做了两件事：
1. **验证图的合法性**（有没有孤立节点、死循环等低级错误）
2. **生成可执行的运行时**（内部优化，支持 stream / invoke 等调用方式）

编译完就能直接用：

```python
result = app.invoke({
    "messages": [{"role": "user", "content": "帮我给老板发邮件，说今天下午请假"}]
})

for msg in result["messages"]:
    print(msg)
```

---

## 8. 完整的工具调用生命周期

这部分稍微细节一点，但理解它能让你以后调 bug 少掉很多头发。

```
用户: "帮我给 alice@example.com 发邮件，说会议改到下午3点"
         │
         ▼
┌──────────────────────────────────────┐
│  call_llm 节点                        │
│                                      │
│  LLM 读取消息后输出：                   │
│  {                                   │
│    "tool_calls": [{                  │
│      "name": "write_email",          │
│      "args": {                       │
│        "to": "alice@example.com",    │
│        "subject": "会议时间变更",     │
│        "content": "Alice 你好，..."   │
│      },                              │
│      "id": "call_abc123"            │  ← 每次调用有唯一 ID
│    }]                               │
│  }                                   │
└──────────────────────────────────────┘
         │
         │ should_continue 看到有 tool_calls → 去 run_tool
         ▼
┌──────────────────────────────────────┐
│  run_tool 节点                        │
│                                      │
│  执行: write_email(                  │
│    to="alice@example.com",          │
│    subject="会议时间变更",            │
│    content="..."                    │
│  )                                   │
│                                      │
│  把结果打包回消息：                    │
│  {                                   │
│    "role": "tool",                  │
│    "content": "Email sent to...",   │
│    "tool_call_id": "call_abc123"    │  ← ID 要对上，LLM 才知道这是哪个调用的结果
│  }                                   │
└──────────────────────────────────────┘
         │
         ▼
        END
```

注意 `tool_call_id` 这个字段——它把"LLM 的请求"和"工具的结果"对应起来。如果你手动构造工具结果消息时忘了带这个 ID，LLM 会一脸懵逼。

---

## 9. 这背后的思想：ReAct 模式

LangGraph 的整体设计来自一篇经典论文提出的 **ReAct** 模式（Reasoning + Acting）：

```
Reason  ─→  思考当前状态，决定下一步做什么
Act     ─→  执行一个动作（调用工具）
Observe ─→  看动作结果，把它加入"记忆"
  ↑                                    │
  └────────── 再次 Reason ─────────────┘
              （直到任务完成）
```

ReAct 的核心洞见是：**不要让 LLM 一次把所有事情想清楚**，而是让它走一步、看一步、再决定下一步。这样它能处理的任务复杂度会大幅提升。

类比人类做事：你想订一张周五的机票，不会一下子脑子里就把所有步骤想清楚——你会先打开订票网站，看看有哪些航班，再根据价格和时间做决定。每一步都依赖上一步的信息。

---

## 10. 动手试试

把这段代码存到 Python 文件里跑一下，看看消息流：

```python
from email_assistant.langgraph_101 import app

result = app.invoke({
    "messages": [{
        "role": "user",
        "content": "请给 bob@example.com 发一封邮件，主题是'明日例会提醒'，告诉他明天上午10点开会，别忘了带上周报。"
    }]
})

# 逐条打印，看看每一步发生了什么
for i, msg in enumerate(result["messages"]):
    print(f"\n── 消息 {i+1}: [{type(msg).__name__}] ──")
    if hasattr(msg, 'content') and msg.content:
        print(f"内容: {msg.content[:150]}")
    if hasattr(msg, 'tool_calls') and msg.tool_calls:
        print(f"工具调用: {[tc['name'] for tc in msg.tool_calls]}")
```

你应该能看到三条消息：用户输入 → AI 决定调用工具 → 工具返回结果。

---

## 小结

五个概念，一张表搞定：

| 概念 | 一句话 | 类比 |
|------|--------|------|
| **State** | Agent 的便利贴，记录当前所有信息 | 菜谱上的进度记录 |
| **Node** | 一个普通 Python 函数，读 State 写 State | 流水线上的工位 |
| **Edge** | 决定执行顺序的连线（可以是条件判断） | 工位之间的传送带 |
| **Tool** | Agent 能调用的外部能力 | 工具箱里的扳手、锤子 |
| **Graph** | 把以上全部组装起来 | 整条流水线 |

理解了这五个概念，你已经掌握了 LangGraph 的核心。接下来我们用这套框架搭一个真正能用的邮件助手——不只是会发邮件，还会自己判断哪些邮件值得回、要不要安排会议。

---

下一篇：[第三篇：邮件分类与回复 Agent](https://github.com/yuzhiquan/agent-from-scratch/blob/main/03_email_assistant.md)
