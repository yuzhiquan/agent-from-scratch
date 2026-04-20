# 第六篇：测试与评估——如何知道 Agent 表现好不好？

> 对应源文件：[tests/test_response.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/tests/test_response.py)，[src/email_assistant/eval/](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/eval/)

---

## 1. Agent 测试为什么比普通代码难？

普通函数的测试很简单：

```python
assert add(1, 2) == 3  # 结果是确定的
```

但 Agent 的输出是自然语言，而且每次运行结果可能略有不同：

```python
# 这样测没有意义
assert agent.reply_to(email) == "Hi Alice, thanks for reaching out..."  # ❌
```

而且评估标准也是模糊的——"邮件写得好"是什么意思？

本项目采用了两种互补策略：

1. **工具调用验证**：不管邮件写得怎样，Agent 有没有**做正确的事**？（查了日历？发了确认邮件？）
2. **LLM 作评审（LLM-as-Judge）**：用另一个 LLM 来判断回复质量是否达标

两者结合，基本覆盖了"能做到"和"做得好"两个维度。

---

## 2. 测试数据集：16 封各类邮件

好的评估离不开好的测试数据。`eval/email_dataset.py` 里准备了 16 封覆盖各种场景的邮件，每封都有"地面真实答案"：

```python
# 示例：一封需要安排会议的邮件
email_input_4 = {
    "author": "Project Manager <pm@client.com>",
    "to": "Lance Martin <lance@company.com>",
    "subject": "Tax season let's schedule call",
    "email_thread": """Lance,
    It's tax season. I'd like to schedule a call next week.
    Are you free Tuesday or Thursday afternoon, about 45 minutes?"""
}

# 地面真实值：这封邮件的正确处理方式
triage_output_4 = "respond"  # 需要回复

# 期望 Agent 调用的工具序列
expected_tool_calls_4 = [
    "check_calendar_availability",  # 先查日历
    "schedule_meeting",             # 安排会议
    "write_email",                  # 发确认邮件
    "done"                          # 完工
]

# 评估标准：LLM 评审时的打分依据
response_criteria_4 = """
• 用 check_calendar_availability 检查周二或周四下午的可用时间
• 确认 45 分钟会议可以安排
• 用 schedule_meeting 发送日历邀请
• 用 write_email 发确认邮件，告知会议已安排
"""
```

### 16 封邮件覆盖的场景

| # | 邮件类型 | 期望分类 | 核心考察点 |
|---|----------|----------|----------|
| 1 | API 文档问题 | respond | 直接回复技术问题 |
| 2 | 公司通讯简报 | ignore | 识别营销邮件 |
| 3 | 数据库维护通知 | notify | 知悉但不回复 |
| 4 | 税务顾问会议请求 | respond | 查日历 + 安排会议 + 发确认 |
| 5 | 报销提醒 | notify | HR 通知类 |
| 6 | 技术会议邀请 | respond | 询问细节 + 注意折扣 |
| 7 | 文档审阅请求 | respond | 确认截止日期 |
| 8 | 女儿游泳课报名 | respond | 识别个人事务邮件 |
| 9 | GitHub PR 评论 | notify | 开发通知 |
| 10 | 季度规划会议 | respond | 查日历 + 提供可用时间 |
| 11 | AWS CPU 报警 | notify | 系统报警不回复 |
| 12 | 订阅自动续费 | notify | 账单通知 |
| 13 | 年度体检提醒 | respond | 个人健康事务 |
| 14 | 社交媒体点赞 | ignore | 社交通知直接忽略 |
| 15 | 联合演示请求 | respond | 安排协作会议 |
| 16 | OpenAI 新模型通讯 | notify | 行业通讯不回复 |

---

## 3. 测试一：工具调用验证

第一个测试很直接——**Agent 有没有调用该调用的工具？**

```python
@pytest.mark.langsmith(output_keys=["expected_calls"])
@pytest.mark.parametrize(
    "email_input,email_name,criteria,expected_calls",
    create_response_test_cases()  # 只测 triage_output == "respond" 的邮件
)
def test_email_dataset_tool_calls(email_input, email_name, criteria, expected_calls):
    """验证工具调用是否完整"""

    # 运行 Agent
    email_assistant, thread_config, _ = setup_assistant()
    result = email_assistant.invoke({"email_input": email_input}, config=thread_config)

    # 从最终状态提取实际工具调用
    state = email_assistant.get_state(thread_config)
    extracted_tool_calls = extract_tool_calls(state.values["messages"])

    # 判断：期望的工具有没有都调了？
    missing_calls = [
        call for call in expected_calls
        if call.lower() not in extracted_tool_calls
    ]
    # 额外调用是允许的，缺少必要调用才算失败
    assert len(missing_calls) == 0
```

这里有一个宽松策略：**只要期望的工具都出现了就行，多调了没关系**。

例如，邮件 #4 期望 `["check_calendar", "schedule_meeting", "write_email", "done"]`：

```
Agent 实际调用：
  check_calendar_availability("Tuesday")    ← 期望里有 ✓
  check_calendar_availability("Thursday")   ← 多余的，但没关系
  schedule_meeting(...)                     ← 期望里有 ✓
  write_email(...)                          ← 期望里有 ✓
  Done()                                    ← 期望里有 ✓
→ 测试通过
```

---

## 4. 测试二：LLM 作评审

第二个测试更高级——**回复的内容质量怎么样？**

用一个专门的 LLM 来当"考官"：

```python
class CriteriaGrade(BaseModel):
    """考官的评分结果"""
    grade: bool = Field(description="是否通过？")
    justification: str = Field(description="理由，含具体例子")

criteria_eval_llm = init_chat_model("openai:gpt-4o") \
    .with_structured_output(CriteriaGrade)


@pytest.mark.langsmith(output_keys=["criteria"])
@pytest.mark.parametrize(...)
def test_response_criteria_evaluation(email_input, email_name, criteria, expected_calls):
    """LLM 评审：回复内容是否达标？"""

    # 运行 Agent
    email_assistant, thread_config, _ = setup_assistant()
    result = email_assistant.invoke({"email_input": email_input}, config=thread_config)

    # 把 Agent 的完整对话历史拼成字符串
    state = email_assistant.get_state(thread_config)
    all_messages_str = format_messages_string(state.values["messages"])

    # LLM 考官来打分
    eval_result = criteria_eval_llm.invoke([
        {"role": "system", "content": RESPONSE_CRITERIA_SYSTEM_PROMPT},
        {"role": "user", "content": f"""
            评分标准：{criteria}

            助手的回复：{all_messages_str}

            请判断回复是否满足标准，并给出具体理由。
        """}
    ])

    # 记录评分理由到 LangSmith（方便事后分析）
    t.log_outputs({
        "justification": eval_result.justification,
        "response": all_messages_str,
    })

    assert eval_result.grade  # True/False
```

比如对邮件 #6（会议邀请），评审会检查：
- Agent 有没有询问 AI/ML 工作坊的具体内容？
- 有没有问团队折扣的细节？
- 有没有对早鸟截止日期做出反应？

---

## 5. LangSmith：把测试结果可视化

本项目深度集成了 LangSmith。跑完测试后，你可以在 LangSmith UI 里看到每封邮件的完整处理过程：

```
LangSmith 测试结果示意：

  email_input_1 (API docs question)
    ✓ 工具调用验证通过
      提取到: write_email, done
    ✓ LLM 评审通过
      理由: "Agent 确认会调查 /auth/refresh 和 /auth/validate 两个端点..."

  email_input_4 (Tax meeting)
    ✓ 工具调用验证通过
      提取到: check_calendar_availability, schedule_meeting, write_email, done
    ✓ LLM 评审通过
      理由: "Agent 检查了周四下午的日历，安排了 45 分钟会议..."

  总计: 9/9 需要回复的邮件全部通过
```

在测试里，用 `t.log_inputs` 和 `t.log_outputs` 就能把数据同步到 LangSmith：

```python
from langsmith import testing as t

def test_xxx(...):
    t.log_inputs({"module": AGENT_MODULE})
    # ... 运行测试 ...
    t.log_outputs({
        "extracted_tool_calls": extracted_tool_calls,
        "justification": eval_result.justification,
        "response": all_messages_str
    })
```

---

## 6. 运行测试

```bash
# 确保 .env 里有 OPENAI_API_KEY 和 LANGSMITH_API_KEY

# 运行全部测试
python tests/run_all_tests.py --all

# 只跑工具调用验证
pytest tests/test_response.py::test_email_dataset_tool_calls \
    --agent-module=email_assistant -v

# 只跑 LLM 评审
pytest tests/test_response.py::test_response_criteria_evaluation \
    --agent-module=email_assistant -v

# 并行跑（省时间）
pytest tests/test_response.py -n auto
```

---

## 7. 写好评估标准的技巧

LLM 评审的质量完全取决于评估标准写得好不好。

**反例（太模糊）：**

```python
# ❌ 考官不知道怎么打分
criteria = "写一封好的回复邮件"
```

**正例（具体可验证）：**

```python
# ✓ 每条都能明确判断"是"或"否"
criteria = """
• 用 check_calendar_availability 检查对方提议的时间段
• 确认 45 分钟会议时长
• 在回复中明确说明提议的具体日期和时间
• 用 write_email 发送回复
"""
```

原则：

| 原则 | 解释 |
|------|------|
| **原子性** | 每条只检查一件事 |
| **可验证性** | 能明确判断"做到了"还是"没做到" |
| **行为导向** | 聚焦 Agent 的操作，而不是文字风格 |
| **完备性** | 覆盖所有关键要求，不遗漏 |

---

## 8. 添加新测试案例

项目测试覆盖不足时，添加新案例只需三步：

```python
# 在 src/email_assistant/eval/email_dataset.py 里追加

# 1. 添加邮件
email_input_17 = {
    "author": "CTO <cto@company.com>",
    "to": "Lance Martin <lance@company.com>",
    "subject": "Urgent: Production outage",
    "email_thread": "Lance, our prod server is down. Investigate ASAP."
}

# 2. 添加期望值
triage_output_17 = "respond"
expected_tool_calls_17 = ["write_email", "done"]

# 3. 添加评估标准
response_criteria_17 = """
• 确认收到紧急情况
• 明确表示会立即调查
• 用 write_email 回复
"""

# 4. 加入列表
email_inputs.append(email_input_17)
triage_outputs_list.append(triage_output_17)
expected_tool_calls.append(expected_tool_calls_17)
response_criteria_list.append(response_criteria_17)
```

---

## 9. 两种测试的局限性

LLM-as-Judge 不是银弹，用之前需要了解它的局限：

```
优点：
  ✓ 能理解语义，不需要精确匹配
  ✓ 可以评估复杂的质量标准
  ✓ 比人工评估成本低很多

局限：
  ✗ 用 AI 评估 AI，本身也可能出错
  ✗ 评分有一定随机性（同一个回复两次评分可能不同）
  ✗ 每次评估都要消耗 API 调用
  ✗ 可能对某些写法有隐性偏好
```

实践建议：

- 关键功能用**工具调用验证**（确定性强）
- 输出质量用 **LLM 评审**（覆盖语义层面）
- 重要的 Agent 上线前加**人工抽检**（最终保障）

---

## 小结

```
完整的 Agent 评估体系：

       质量 ← LLM 评审（语义层）
            ↑
       行为 ← 工具调用验证（确定性层）
            ↑
       功能 ← 单元测试（基础设施层）

全部跑通 → 上线有底气
```

---

## 系列完结

恭喜！你已经跟着这六篇文章，从"什么是 Agent"一路走到了"如何系统地测试 Agent"。

| 篇 | 你掌握了什么 |
|----|------------|
| 第一篇 | Agent 的概念、LangGraph 的选择理由、环境搭建 |
| 第二篇 | Node、Edge、State、Tool、Graph 五大核心概念 |
| 第三篇 | 双层 Agent 架构：分类路由 + 工具调用循环 |
| 第四篇 | `interrupt()` 机制：Agent 执行前的人工审核 |
| 第五篇 | LangGraph Store：从用户行为中学习的记忆系统 |
| 第六篇 | 工具验证 + LLM-as-Judge + LangSmith 评估体系 |

**接下来可以探索：**
- 项目中的 [notebooks/](https://github.com/langchain-ai/agents-from-scratch/blob/main/notebooks/) 目录，每个模块都有配套的交互式笔记
- [email_assistant_hitl_memory_gmail.py](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant_hitl_memory_gmail.py)——接入真实 Gmail 的完整版本
- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)，了解更多高级特性
