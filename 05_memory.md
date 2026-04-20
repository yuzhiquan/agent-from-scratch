# 第五篇：记忆与自适应学习——让 Agent 越用越好

> 对应源文件：[src/email_assistant/email_assistant_hitl_memory.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant_hitl_memory.py)

---

## 1. 问题：聪明但没记性的助手

上一篇的 HITL Agent 已经挺不错了，但它有个毛病：**每次都跟第一次一样，什么都不记得**。

你审核了 100 封邮件，每次都把 Agent 写的"Best regards"改成"Thanks"，但它永远记不住你的偏好。你每次忽略构建系统的通知邮件草稿，但下次来同类邮件，它还是尽职尽责地准备好了草稿等你审核。

这不是一个"越用越好"的助手，顶多算一个"每次都一样"的助手。

**记忆系统**就是解决方案。原理很简单：**把你每次审核操作背后隐含的偏好，提炼出来存下来，下次直接用**。

---

## 2. LangGraph Store：把偏好存下来

LangGraph 提供了 `BaseStore` 接口，本质上是个 key-value 存储，但支持按**命名空间**分类：

```
Store 内容示意：

("email_assistant", "triage_preferences")
  └── "user_preferences": "IGNORE: 构建通知\nRESPOND: 来自妻子的邮件..."

("email_assistant", "response_preferences")
  └── "user_preferences": "结尾用 Thanks 而非 Best regards\n语气轻松一些..."

("email_assistant", "cal_preferences")
  └── "user_preferences": "偏好15分钟会议\n周一不开会..."
```

### 三个记忆空间

| 命名空间 | 存什么 | 什么操作触发更新 |
|----------|--------|-----------------|
| `triage_preferences` | 哪类邮件要回复/忽略/通知 | 你忽略了一封 Agent 准备回复的邮件 |
| `response_preferences` | 邮件语气、格式、措辞习惯 | 你修改了 Agent 的邮件草稿 |
| `cal_preferences` | 会议时长、不开会的时间段等 | 你修改了 Agent 安排的会议 |

---

## 3. 读写记忆的两个函数

代码里封装了两个简单函数：

```python
def get_memory(store, namespace, default_content=None):
    """读记忆。第一次用时，用默认值初始化。"""
    user_preferences = store.get(namespace, "user_preferences")

    if user_preferences:
        return user_preferences.value   # 已有记忆，直接用
    else:
        store.put(namespace, "user_preferences", default_content)
        return default_content          # 初次使用，返回默认值


def update_memory(store, namespace, messages):
    """更新记忆。不是简单覆盖，而是让 LLM 智能合并。"""
    current = store.get(namespace, "user_preferences")

    # 用 LLM 来做"增量更新"
    llm = init_chat_model("openai:gpt-4.1").with_structured_output(UserPreferences)
    result = llm.invoke([
        {"role": "system", "content": MEMORY_UPDATE_INSTRUCTIONS.format(
            current_profile=current.value,
            namespace=namespace
        )},
    ] + messages)   # messages 包含触发本次更新的上下文

    store.put(namespace, "user_preferences", result.user_preferences)
```

---

## 4. 增量更新：记忆管理最重要的原则

记忆更新最容易犯的错是**"新内容完全覆盖旧内容"**——你新学到用户喜欢简短邮件，然后把之前学到的"结尾用 Thanks"给冲掉了，下次又用回"Best regards"……

本项目用一个精心设计的 Prompt 来避免这个问题：

```
# 记忆更新规则（最重要的部分）

你是一个记忆管理器，规则如下：
- 永远不要覆盖整个记忆档案
- 只添加新的信息
- 只修改与反馈直接矛盾的具体事实
- 保留所有其他已有信息
- 保持原有的格式风格
```

来个具体例子感受一下：

```
当前记忆：
  RESPOND: 妻子发来的邮件、具体技术问题、系统管理通知
  IGNORE:  营销邮件

用户这次忽略了一个"系统管理通知"的邮件草稿
  ↓
LLM 更新后：
  RESPOND: 妻子发来的邮件、具体技术问题   ← "系统管理通知"被移走了
  NOTIFY:  系统管理通知                  ← 移到这里了
  IGNORE:  营销邮件                      ← 保留，没动
```

不是粗暴替换，而是**外科手术式的精准修改**。

---

## 5. 哪些操作会触发记忆更新？

记忆更新发生在 `interrupt_handler` 里，每种用户操作对应不同的记忆更新：

```python
# 场景1: 用户修改了邮件草稿 → 学习回复风格
if response["type"] == "edit" and tool_call["name"] == "write_email":
    observation = tool.invoke(edited_args)
    result.append(...)
    # 记下：原来写的 vs 用户改成什么
    update_memory(store, ("email_assistant", "response_preferences"), [{
        "role": "user",
        "content": f"用户修改了邮件。原稿: {initial_tool_call}，改成: {edited_args}。"
    }])

# 场景2: 用户修改了会议安排 → 学习日历偏好
elif response["type"] == "edit" and tool_call["name"] == "schedule_meeting":
    observation = tool.invoke(edited_args)
    result.append(...)
    update_memory(store, ("email_assistant", "cal_preferences"), [{
        "role": "user",
        "content": f"用户修改了会议安排。原来: {initial_tool_call}，改成: {edited_args}。"
    }])

# 场景3: 用户忽略了邮件草稿 → 学习分类偏好
elif response["type"] == "ignore" and tool_call["name"] == "write_email":
    result.append({"role": "tool",
                  "content": "User ignored. End workflow.",
                  "tool_call_id": tool_call["id"]})
    goto = END
    # 这类邮件不应该被分类为 respond
    update_memory(store, ("email_assistant", "triage_preferences"),
        state["messages"] + result + [{
            "role": "user",
            "content": "用户忽略了草稿，说明这类邮件不应该回复。更新分类规则。"
        }]
    )

# 场景4: 用户给了文字反馈 → 学习回复偏好
elif response["type"] == "response" and tool_call["name"] == "write_email":
    result.append({"role": "tool",
                  "content": f"User feedback: {user_feedback}",
                  "tool_call_id": tool_call["id"]})
    update_memory(store, ("email_assistant", "response_preferences"),
        state["messages"] + result + [{
            "role": "user",
            "content": "根据用户反馈更新回复风格偏好。"
        }]
    )
```

---

## 6. 记忆如何影响 Agent 行为

有了记忆之后，各个节点在执行时都会先加载相关的记忆：

### 分类路由：加载分类偏好

```python
def triage_router(state: State, store: BaseStore):
    # 加载（或初始化）分类规则
    triage_instructions = get_memory(
        store,
        ("email_assistant", "triage_preferences"),
        default_triage_instructions  # 第一次用这个默认值
    )

    # 用记忆里的规则来分类，而不是永远用默认规则
    system_prompt = triage_system_prompt.format(
        background=default_background,
        triage_instructions=triage_instructions,  # ← 来自记忆，会越来越准
    )
    ...
```

### LLM 调用：加载回复和日历偏好

```python
def llm_call(state: State, store: BaseStore):
    response_preferences = get_memory(
        store,
        ("email_assistant", "response_preferences"),
        default_response_preferences
    )
    cal_preferences = get_memory(
        store,
        ("email_assistant", "cal_preferences"),
        default_cal_preferences
    )

    return {
        "messages": [llm_with_tools.invoke(
            [{"role": "system", "content": agent_system_prompt.format(
                response_preferences=response_preferences,  # ← 来自记忆
                cal_preferences=cal_preferences,            # ← 来自记忆
                ...
            )}] + state["messages"]
        )]
    }
```

> LangGraph 会自动将 `store` 注入到声明了 `store: BaseStore` 参数的节点函数，不需要手动传。

---

## 7. 一次完整的记忆学习过程

```
第一次：Agent 起草了一封正式邮件，你把结尾从 "Best regards" 改成了 "Thanks"
    ↓
update_memory(response_preferences):
  "用户把 Best regards 改成了 Thanks，说明他偏好更轻松的结尾"
    ↓
记忆更新为:
  "结尾用 Thanks 而非 Best regards，语气适当轻松..."

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

第二次：同类邮件来了
    ↓
llm_call 读取记忆，系统提示里现在有了 "结尾用 Thanks"
    ↓
Agent 直接写 "Thanks, Lance"——你不需要再改了
    ↓
你点 "accept"
✓ 记忆发挥作用，打扰你的次数减少了
```

---

## 8. 配置带记忆的 Agent

需要同时提供 Checkpointer（支持 interrupt）和 Store（支持记忆）：

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

checkpointer = MemorySaver()  # 短期：支持 interrupt/resume
store = InMemoryStore()       # 长期：跨对话的持久化记忆

# 编译时两个都要传
email_assistant = overall_workflow.compile(
    checkpointer=checkpointer,
    store=store
)
```

**生产环境提示**：`InMemoryStore` 重启就清空了。生产用 PostgreSQL：

```python
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

checkpointer = PostgresSaver.from_conn_string("postgresql://...")
store = PostgresStore.from_conn_string("postgresql://...")
```

---

## 9. 动手感受记忆效果

```python
from email_assistant.email_assistant_hitl_memory import email_assistant
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

checkpointer = MemorySaver()
store = InMemoryStore()
app = email_assistant.compile(checkpointer=checkpointer, store=store)

# 处理第一封邮件，忽略草稿（暗示这类邮件不需要回复）
email_1 = {
    "author": "newsletter@tech.com",
    "to": "lance@langchain.com",
    "subject": "Weekly Tech Digest",
    "email_thread": "This week in tech: new model releases..."
}
config_1 = {"configurable": {"thread_id": "t-001"}}
app.invoke({"email_input": email_1}, config=config_1)
app.invoke(Command(resume={"type": "ignore"}), config=config_1)

# 看看记忆发生了什么变化
mem = store.get(("email_assistant", "triage_preferences"), "user_preferences")
print("更新后的分类规则：")
print(mem.value)
# 应该能看到 "Weekly Tech Digest" 相关的邮件被加入了 IGNORE 类别

# 下次处理同类邮件……理论上它会直接分类为 ignore，不再打扰你
```

---

## 小结

记忆系统的核心设计：

```
用户行为（隐性反馈）
       │
       ▼
 update_memory()
  用 LLM 做增量更新   ← 关键：不覆盖，只精准修改
       │
       ▼
  LangGraph Store
  三个命名空间：triage / response / cal
       │
       ▼
  下次同类情况
  Agent 直接采用学到的偏好 → 减少打扰
```

三条原则：

1. **从行为推断偏好**，不要期望用户主动说出偏好
2. **增量更新，不覆盖**，学到新东西不能把旧东西忘掉
3. **高置信度才更新**，只有明确的行为信号（忽略/修改）才触发

---

下一篇：[第六篇：测试与评估](https://github.com/yuzhiquan/agent-from-scratch/blob/main/06_evaluation.md)
