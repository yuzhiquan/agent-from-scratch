# 第四篇：人机协作（Human-in-the-Loop）——让 Agent 更安全可控

> 对应源文件：[src/email_assistant/email_assistant_hitl.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant_hitl.py)

---

## 1. 为什么需要人机协作？

上一篇的邮件助手已经能自动处理邮件了，但想象一下这几个场景：

- Agent 起草了一封措辞有点冲的邮件，但你根本不知道，它已经发出去了
- Agent 把你周五下午安排得满满当当，你本来打算早走的
- 一封你其实想忽略的邮件，Agent 热心地回复了

这些问题的根源是：**Agent 完全自主行动，没有给你插手的机会**。

**Human-in-the-Loop（HITL）** 就是解法——在 Agent 执行关键操作之前，暂停一下，让你来决定要不要继续、要不要修改。

想象你雇了个效率极高但偶尔会过于积极的助手。HITL 就是在他发邮件之前，先把草稿递给你看一眼——你可以说"发吧"，也可以说"等等，这句话改一改"，或者"算了，这封不发了"。

---

## 2. HITL 的核心机制：`interrupt()`

LangGraph 提供了 `interrupt()` 函数，让 Agent 在任意节点**冻结执行**，等待外部输入后再恢复：

```python
from langgraph.types import interrupt

def interrupt_handler(state: State):
    request = {
        "action_request": {
            "action": "write_email",
            "args": {"to": "alice@...", "subject": "...", "content": "..."}
        },
        "config": {
            "allow_ignore": True,  # 可以拒绝
            "allow_respond": True, # 可以给文字反馈
            "allow_edit": True,    # 可以修改内容
            "allow_accept": True,  # 可以直接通过
        },
        "description": "原始邮件内容..."
    }

    # 🔴 执行到这里：Agent 停下来，状态序列化保存
    response = interrupt([request])[0]

    # 用户做出响应后，从这里继续
    if response["type"] == "accept":
        # 执行工具...
```

### `interrupt()` 的工作原理

```
Agent 正常运行
    │
    ▼
[interrupt_handler 节点]
    │
    ▼
response = interrupt([request])
    │
    └── 这里暂停！LangGraph 把当前状态序列化存进 Checkpointer
              │
              │  （用户在 UI 上看到请求，做出决定）
              │
    ┌─────────┘  恢复！把用户的响应作为 interrupt() 的返回值
    │
    ▼
根据 response["type"] 继续处理
```

这整套机制需要 **Checkpointer** 配合——没有它，Agent 的状态无法在暂停期间保存，也无法恢复。

---

## 3. 用户的四种响应方式

人类审核时有四种选择，每种对应不同的 Agent 行为：

| 响应类型 | 含义 | Agent 怎么做 |
|----------|------|-------------|
| `accept` | "就这样，发吧" | 用原始参数执行工具 |
| `edit` | "我改一下再发" | 用你修改后的参数执行 |
| `ignore` | "算了，不搞了" | 不执行，结束工作流 |
| `response` | "我有个想法，你重新搞" | 不执行，把你的反馈传给 LLM 重新生成 |

---

## 4. 完整的中断处理器代码解析

```python
def interrupt_handler(state: State) -> Command[Literal["llm_call", "__end__"]]:
    result = []
    goto = "llm_call"  # 默认执行完继续循环

    for tool_call in state["messages"][-1].tool_calls:

        # 只有这三种工具需要人工审核
        # check_calendar_availability 这种只读操作不需要打扰用户
        hitl_tools = ["write_email", "schedule_meeting", "Question"]

        if tool_call["name"] not in hitl_tools:
            # 直接执行，不中断
            tool = tools_by_name[tool_call["name"]]
            observation = tool.invoke(tool_call["args"])
            result.append({"role": "tool", "content": observation,
                          "tool_call_id": tool_call["id"]})
            continue

        # 构建给用户看的展示内容
        email_markdown = format_email_markdown(...)  # 原始邮件
        tool_display = format_for_display(tool_call) # 工具调用的内容
        description = email_markdown + tool_display  # 合并展示

        # 不同工具，给用户的操作权限不同
        if tool_call["name"] == "write_email":
            config = {"allow_ignore": True, "allow_respond": True,
                     "allow_edit": True, "allow_accept": True}
            # 邮件草稿：四种操作都开放
        elif tool_call["name"] == "Question":
            config = {"allow_ignore": True, "allow_respond": True,
                     "allow_edit": False, "allow_accept": False}
            # Agent 在问你问题：只能回答(respond)或忽略(ignore)

        request = {
            "action_request": {"action": tool_call["name"], "args": tool_call["args"]},
            "config": config,
            "description": description
        }

        response = interrupt([request])[0]  # ← 暂停，等你

        # ── 根据你的选择，决定怎么继续 ──

        if response["type"] == "accept":
            tool = tools_by_name[tool_call["name"]]
            observation = tool.invoke(tool_call["args"])  # 原始参数
            result.append({"role": "tool", "content": observation,
                          "tool_call_id": tool_call["id"]})

        elif response["type"] == "edit":
            edited_args = response["args"]["args"]  # 你改过的参数

            # 更新消息历史中的工具调用记录（保持状态一致）
            ai_message = state["messages"][-1]
            current_id = tool_call["id"]
            updated_tool_calls = [
                tc for tc in ai_message.tool_calls if tc["id"] != current_id
            ] + [{"type": "tool_call", "name": tool_call["name"],
                  "args": edited_args, "id": current_id}]
            result.append(ai_message.model_copy(
                update={"tool_calls": updated_tool_calls}
            ))

            observation = tool.invoke(edited_args)  # 用修改后的参数
            result.append({"role": "tool", "content": observation,
                          "tool_call_id": current_id})

        elif response["type"] == "ignore":
            result.append({"role": "tool",
                          "content": "User ignored. End the workflow.",
                          "tool_call_id": tool_call["id"]})
            goto = END  # 直接结束，别再循环了

        elif response["type"] == "response":
            user_feedback = response["args"]
            result.append({"role": "tool",
                          "content": f"User feedback: {user_feedback}",
                          "tool_call_id": tool_call["id"]})
            # goto 仍然是 "llm_call"，让 LLM 根据反馈重新生成

    return Command(goto=goto, update={"messages": result})
```

---

## 5. 整体流程图

```
邮件输入
    │
    ▼
[triage_router]
    │
    ├─ "respond" ──────────────────────────────────┐
    │                                              │
    ├─ "notify" ──→ [triage_interrupt_handler]      │
    │                    │                         │
    │         用户点"respond" ──→ [response_agent] ←┘
    │         用户点"ignore"  ──→ END
    │
    └─ "ignore" ──→ END

               [response_agent 子图内部]
                         │
                    [llm_call]
                         │
                     有工具调用？
                         │
                     Done → END
                         │
               write_email / schedule_meeting / Question
                         │
                    [interrupt_handler]
                         │
                    ┌────┴────┐
                  暂停        等用户响应
                    │
            accept / edit → 执行工具 → [llm_call] 继续
            ignore → END
            response → 把反馈传给 [llm_call] 重新生成
```

---

## 6. "通知"类邮件也能插手

除了工具调用的中断，系统在**分类阶段**也加了一个中断——当邮件被分类为 "notify" 时，用户可以选择要不要亲自回复：

```python
def triage_interrupt_handler(state: State):
    """处理 notify 类邮件：让用户决定要不要回复"""

    request = {
        "action_request": {
            "action": "Email Assistant: notify",
            "args": {}
        },
        "config": {
            "allow_ignore": True,   # 确认知悉，不回复
            "allow_respond": True,  # 我想回复，给我传递内容
            "allow_edit": False,    # 没有可以编辑的内容
            "allow_accept": False,  # 没有可以直接接受的操作
        },
        "description": email_markdown  # 展示邮件内容
    }

    response = interrupt([request])[0]

    if response["type"] == "response":
        # 用户说"我想回复，内容是这样的..."
        user_input = response["args"]
        return Command(
            goto="response_agent",
            update={"messages": [
                {"role": "user", "content": f"Email: {email_markdown}"},
                {"role": "user", "content": f"User wants to reply: {user_input}"}
            ]}
        )
    elif response["type"] == "ignore":
        return Command(goto=END, update={"messages": []})
```

---

## 7. `Question` 工具：Agent 主动求助

当 Agent 遇到没有上下文回答的问题时，它可以用 `Question` 工具来反问你：

```python
@tool
class Question(BaseModel):
    """当邮件问了你一个 Agent 没法自己回答的问题时，向用户提问"""
    content: str
```

举个例子，收到邮件：「Lance，请问 LangChain 目前支持哪些向量数据库？」

```
[llm_call]
  "邮件问了一个技术问题，但我不确定具体的列表，需要问用户"
  → tool_call: Question("LangChain 支持哪些向量数据库？")
        │
        ▼ interrupt → 你看到问题
        │
 你回复: "支持 Pinecone, Chroma, Weaviate, FAISS..."
        │
        ▼ response["type"] == "response"
        │ 把你的答案作为工具结果加入消息
        │
[llm_call 再次]
  "现在有了答案，起草回复邮件"
  → write_email(...)
```

`Question` 工具的配置故意不开放 `edit` 和 `accept`——因为这是 Agent 在问你问题，只有"回答"和"忽略"两个合理操作：

```python
elif tool_call["name"] == "Question":
    config = {
        "allow_ignore": True,
        "allow_respond": True,
        "allow_edit": False,   # 问题没有可编辑的内容
        "allow_accept": False, # 问题不能"直接接受"
    }
```

---

## 8. 与基础版的差异对比

| 方面 | 基础版 | HITL 版 |
|------|--------|---------|
| 发邮件 | 直接发，不问你 | 先给你看草稿 |
| 安排会议 | 直接安排 | 先给你确认 |
| notify 邮件 | 直接结束 | 问你要不要回复 |
| 不确定的问题 | 胡乱猜 | 用 Question 问你 |

代码上最核心的变化：

```python
# 基础版：工具执行后直接回 LLM 继续循环
agent_builder.add_edge("environment", "llm_call")

# HITL 版：工具执行前先经过 interrupt_handler
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    {"interrupt_handler": "interrupt_handler", END: END}
)
# interrupt_handler 自己控制是继续还是结束
```

---

## 9. 实践：运行 HITL Agent

```python
from email_assistant.email_assistant_hitl import email_assistant
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

# Checkpointer 是 HITL 的必需品！没有它，interrupt 无法工作
checkpointer = MemorySaver()
app = email_assistant.compile(checkpointer=checkpointer)

email_input = {
    "author": "alice@company.com",
    "to": "lance@langchain.com",
    "subject": "Meeting Request",
    "email_thread": "Hi Lance, could we meet Thursday to discuss the new feature?"
}

config = {"configurable": {"thread_id": "demo-hitl-001"}}

# 第一次调用：Agent 会在发邮件前暂停
result = app.invoke({"email_input": email_input}, config=config)
# 此时 Agent 处于暂停状态，等你审核邮件草稿

# 看看 Agent 起草了什么
print(result)

# 模拟用户点"接受"
final = app.invoke(Command(resume={"type": "accept"}), config=config)
print("邮件已发出！")

# 或者你想修改一下再发
# final = app.invoke(
#     Command(resume={"type": "edit", "args": {"args": {
#         "to": "alice@company.com",
#         "subject": "Re: Meeting Request",
#         "content": "Hi Alice, Thursday at 2pm works for me!"
#     }}}),
#     config=config
# )
```

---

## 小结

HITL 的三个关键：

```
interrupt()          Checkpointer         Command(resume=...)
     │                    │                      │
  暂停执行            保存/恢复状态           带用户响应恢复
```

**什么操作值得加 HITL？** 参考这个原则：操作是否**不可逆 + 有外部影响**。
- 发邮件 ✓（发出去了就收不回来）
- 安排会议 ✓（影响别人的日历）
- 查日历 ✗（只读，随便查）
- 生成草稿 ✗（还没发出去，不影响外部）

下一篇更有意思——我们让 Agent 从你每次的审核操作中学习，逐渐减少打扰你的次数。

---

下一篇：[第五篇：记忆与自适应学习](https://github.com/yuzhiquan/agent-from-scratch/blob/main/05_memory.md)
