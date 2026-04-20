# 第三篇：构建邮件分类与回复 Agent

> 对应源文件：[src/email_assistant/email_assistant.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant.py)

---

## 1. 从简单到复杂：本篇的升级

上一篇的极简 Agent 只做一件事——发邮件。但真实场景远比这复杂：

- **不是所有邮件都值得回复**。营销简报、抄送的 FYI 邮件，直接忽略就行，不然 Agent 会把你的时间全浪费在垃圾邮件上。
- **回复有时候是多步操作**。比如收到一封"你有空开个会吗"，Agent 需要先查日历、找到空闲时间、安排会议、最后再发确认邮件——四步。
- **Agent 需要知道什么时候"完工了"**，不然它会没完没了地干下去。

本篇介绍的 `email_assistant.py` 用**双层架构**解决了这些问题：

```
外层：分类路由（决策层）
  ↓  判断邮件属于哪类
  ↓
  ├── "要回复" → 内层：回复 Agent（执行层）
  │                ↓
  │           [LLM 决策] ←──── [工具执行]
  │                ↓               ↑
  │            (循环，直到调用 Done 工具)
  │
  ├── "忽略" → 结束
  └── "知悉" → 结束
```

---

## 2. 数据模型：先理解数据流

在看逻辑之前，先搞清楚数据长什么样：

```python
# src/email_assistant/schemas.py

# 分类结果：LLM 必须按这个格式输出
class RouterSchema(BaseModel):
    reasoning: str          # LLM 的推理过程（透明化，便于调试）
    classification: Literal["ignore", "respond", "notify"]

# Agent 运行时的完整状态
class State(MessagesState):
    email_input: dict       # 原始邮件
    classification_decision: Literal["ignore", "respond", "notify"]

# 从外部输入的初始数据（只有邮件）
class StateInput(TypedDict):
    email_input: dict
```

邮件数据格式：

```python
email_input = {
    "author": "alice.smith@company.com",
    "to": "lance@langchain.com",
    "subject": "Quick question about API documentation",
    "email_thread": "Hi Lance, I noticed some endpoints are missing..."
}
```

---

## 3. 工具：Agent 的"手"

这个 Agent 有四个工具，覆盖了邮件处理的主要场景：

```python
# 发邮件
@tool
def write_email(to: str, subject: str, content: str) -> str:
    """Write and send an email."""
    return f"Email sent to {to} with subject '{subject}'"

# 查日历空闲
@tool
def check_calendar_availability(day: str) -> str:
    """Check calendar availability for a given day."""
    return "Available slots: 9:00-10:00, 14:00-15:00, 16:00-17:00"

# 安排会议
@tool
def schedule_meeting(
    attendees: list[str], subject: str,
    duration_minutes: int, preferred_day: datetime, start_time: int
) -> str:
    """Schedule a calendar meeting."""
    return f"Meeting '{subject}' scheduled..."

# 完工信号（告诉 Agent 可以停了）
@tool
class Done(BaseModel):
    """E-mail has been sent. Use this to indicate task is complete."""
    done: bool
```

| 工具 | 什么时候用 |
|------|-----------|
| `write_email` | 需要回复邮件时 |
| `check_calendar_availability` | 收到会议请求时，先看看哪天有空 |
| `schedule_meeting` | 确定时间后，正式安排进日历 |
| `Done` | 所有事情做完了，通知系统结束 |

---

## 4. 第一层：分类路由

分类路由是整个系统的入口，负责回答一个问题：**这封邮件，我该怎么处理？**

它用的是 LLM 的**结构化输出**——强制 LLM 按指定格式回答，而不是说一堆废话：

```python
# 结构化输出：LLM 只能返回 RouterSchema 格式的 JSON
llm_router = llm.with_structured_output(RouterSchema)

def triage_router(state: State) -> Command[Literal["response_agent", "__end__"]]:
    """分析邮件，决定去哪个节点"""

    author, to, subject, email_thread = parse_email(state["email_input"])

    # 系统提示：告诉 LLM 它是个邮件分类专家
    system_prompt = triage_system_prompt.format(
        background=default_background,        # "我是 Lance，LangChain 工程师"
        triage_instructions=default_triage_instructions  # 分类规则
    )

    result = llm_router.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": triage_user_prompt.format(
            author=author, to=to, subject=subject, email_thread=email_thread
        )},
    ])

    # 根据分类结果，用 Command 同时更新状态 + 跳转节点
    if result.classification == "respond":
        print("📧 RESPOND - 需要回复")
        return Command(
            goto="response_agent",
            update={
                "classification_decision": "respond",
                "messages": [{"role": "user",
                              "content": f"Respond to the email: {email_markdown}"}]
            }
        )
    elif result.classification == "ignore":
        print("🚫 IGNORE - 直接忽略")
        return Command(goto=END, update={"classification_decision": "ignore"})
    elif result.classification == "notify":
        print("🔔 NOTIFY - 知悉即可")
        return Command(goto=END, update={"classification_decision": "notify"})
```

### 分类规则是什么？

系统内置了一套合理的默认规则，可以在 `prompts.py` 里自定义：

```
需要忽略（IGNORE）：
  - 营销简报、促销邮件
  - 垃圾邮件
  - 只被抄送、没有直接问题的 FYI 邮件

知悉即可（NOTIFY）：
  - 同事请假通知
  - CI/CD 构建/部署通知
  - 没有行动项的项目状态更新
  - GitHub 通知

需要回复（RESPOND）：
  - 同事的直接技术问题
  - 需要确认的会议请求
  - 管理层需要回应的请求
  - 客户询问项目状态
  - 和家人相关的个人提醒
```

### `Command` 对象是什么？

```python
# Command 是 LangGraph 的特殊返回值，让你同时做两件事：
return Command(
    goto="response_agent",    # 1. 跳转到哪个节点
    update={                  # 2. 更新哪些 State 字段
        "classification_decision": "respond",
        "messages": [...]
    }
)
```

如果用普通的条件边，路由逻辑和状态更新就得分开写，代码会更乱。`Command` 把两者合并了，更清晰。

---

## 5. 第二层：回复 Agent（工具调用循环）

回复 Agent 是个**死循环**（放心，是受控的那种）：LLM 决策 → 执行工具 → LLM 再决策 → 执行工具 → … → 直到 LLM 调用 `Done`。

```python
# 强制 LLM 每次必须调用工具（不允许直接回话）
llm_with_tools = llm.bind_tools(tools, tool_choice="any")

def llm_call(state: State):
    """LLM 看看当前情况，决定调哪个工具"""
    return {
        "messages": [
            llm_with_tools.invoke(
                [{"role": "system", "content": agent_system_prompt.format(
                    tools_prompt=AGENT_TOOLS_PROMPT,
                    background=default_background,
                    response_preferences=default_response_preferences,
                    cal_preferences=default_cal_preferences
                )}]
                + state["messages"]  # 包含所有历史（邮件内容、之前的工具调用结果）
            )
        ]
    }

def tool_node(state: State):
    """把 LLM 要调的工具真正跑一遍"""
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append({
            "role": "tool",
            "content": observation,
            "tool_call_id": tool_call["id"]
        })
    return {"messages": result}

def should_continue(state: State) -> Literal["Action", "__end__"]:
    """循环还是结束？"""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        for tool_call in last_message.tool_calls:
            if tool_call["name"] == "Done":
                return END      # LLM 主动宣布完工
            else:
                return "Action" # 还有工具要跑
```

### 一次完整的会议安排流程

收到邮件：「Lance，你下周有空开个 45 分钟的会吗？周二或周四下午都行。」

```
触发：Respond to the email: [邮件内容]
   │
   ▼ llm_call（第1次）
   LLM: "需要先看日历" → tool_call: check_calendar_availability("Tuesday")
   │
   ▼ tool_node
   工具结果: "Tuesday available: 14:00-15:00, 16:00-17:00"
   │
   ▼ llm_call（第2次）
   LLM: "周二下午2点有空，安排会议" → tool_call: schedule_meeting(Tuesday 14:00, 45min)
   │
   ▼ tool_node
   工具结果: "Meeting scheduled: Tuesday 14:00-14:45"
   │
   ▼ llm_call（第3次）
   LLM: "会议安排好了，发确认邮件" → tool_call: write_email(to=..., ...)
   │
   ▼ tool_node
   工具结果: "Email sent"
   │
   ▼ llm_call（第4次）
   LLM: "所有事情都做完了" → tool_call: Done(done=True)
   │
   ▼ should_continue 看到 Done → END
```

---

## 6. 组装：把两层拼在一起

```python
# 内层 Agent（循环子图）
agent_builder = StateGraph(State)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("environment", tool_node)
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges("llm_call", should_continue,
    {"Action": "environment", END: END})
agent_builder.add_edge("environment", "llm_call")  # 核心：工具执行后回到 LLM
agent = agent_builder.compile()

# 外层工作流（分类 + Agent）
overall_workflow = (
    StateGraph(State, input=StateInput)
    .add_node(triage_router)
    .add_node("response_agent", agent)  # 把整个子图当成一个节点
    .add_edge(START, "triage_router")
)

email_assistant = overall_workflow.compile()
```

内层子图被当成一个普通节点嵌入外层，这是 LangGraph 的**子图（Subgraph）**特性——好处是：
- **逻辑封装**：内层循环对外层完全透明
- **独立可测**：可以单独测试内层 Agent

### 完整架构图

```
邮件输入
  │
  ▼
[triage_router]
  │
  ├─ "respond" ──────────────────────────────┐
  │                                          │
  ├─ "ignore" ──→ END                        ▼
  │                               [response_agent 子图]
  └─ "notify" ──→ END                        │
                                    ┌────────┘
                                    ▼
                                [llm_call] ←──────┐
                                    │             │
                             有工具调用？          │
                                    │             │
                                Done → END        │
                                    │             │
                                其他工具 ──→ [tool_node]
```

---

## 7. Prompt 设计的细节

Agent 的行为完全由 System Prompt 驱动。看一下核心指令：

```
# 角色
你是一个顶级执行助理。

# 工具
你有以下工具可以使用：[工具描述]

# 执行步骤（关键！）
1. 仔细分析邮件内容
2. 始终调用工具，每次只调一个，直到完成
3. 回复邮件用 write_email
4. 会议请求：先 check_calendar_availability，再 schedule_meeting，再 write_email 确认
5. 发完邮件后，用 Done 表示完工

# 背景（让 LLM 知道自己在替谁工作）
我是 Lance，LangChain 工程师。

# 回复偏好（决定语气和格式）
使用专业简洁的语言。提到截止日期时必须明确确认...

# 日历偏好
优先30分钟会议，15分钟也接受。
```

> **一个常见误区**：很多人以为 Prompt 写得越长越好。但对于 Agent 来说，指令越具体越好——"每次只调一个工具"这条指令，防止了 LLM 一次性调多个工具导致执行混乱。

---

## 8. 运行一下试试

```python
from email_assistant.email_assistant import email_assistant
from langgraph.checkpoint.memory import MemorySaver

app = email_assistant.compile(checkpointer=MemorySaver())

# 来一封需要安排会议的邮件
email_input = {
    "author": "alice@company.com",
    "to": "lance@langchain.com",
    "subject": "Would you be able to meet this week?",
    "email_thread": "Hi Lance, would love to sync about the new API. Free Thursday or Friday afternoon?"
}

config = {"configurable": {"thread_id": "demo-001"}}
result = app.invoke({"email_input": email_input}, config=config)

print(f"分类结果: {result['classification_decision']}")
# 输出: 分类结果: respond

# 看看 Agent 做了什么
for msg in result["messages"]:
    if hasattr(msg, 'tool_calls') and msg.tool_calls:
        print(f"调用工具: {[tc['name'] for tc in msg.tool_calls]}")
# 输出: 调用工具: ['check_calendar_availability']
# 输出: 调用工具: ['write_email']
# 输出: 调用工具: ['Done']
```

---

## 小结

本篇的核心是**双层架构**的设计：

| 层级 | 职责 | 关键技术点 |
|------|------|------------|
| **外层：分类路由** | 判断邮件类型，决定走哪条路 | 结构化输出 + `Command` 路由 |
| **内层：回复 Agent** | 多步骤执行具体任务 | 工具循环 + `Done` 终止信号 |

两层分开的好处：分类逻辑和执行逻辑互不干扰，各自可以单独修改和测试。

但现在这个 Agent 还有个问题——它会**自作主张**地发邮件和安排会议，你根本来不及审核。下一篇我们来解决这个问题。

---

下一篇：[第四篇：人机协作（Human-in-the-Loop）](https://github.com/yuzhiquan/agent-from-scratch/blob/main/04_hitl.md)
