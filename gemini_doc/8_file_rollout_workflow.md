# 6. RolloutWorkflow - 采样工作流接口

`RolloutWorkflow` 是 AReaL 系统中连接“模型采样”与“环境反馈”的桥梁。它定义了如何从模型生成回复（Rollout）并将其转化为训练数据（Trajectory）的逻辑。

## 文件路径
`areal/api/workflow_api.py`

## 主要功能
实现了一个 **抽象的工作流基类**。通过继承此基类，用户可以灵活定义复杂的采样行为：
1.  **单次推理 (Single-turn)**: 简单的 Prompt -> Response 过程。
2.  **多步推理 (Multi-turn/Agentic)**: 模型在多个步骤中与工具或环境交互。
3.  **轨迹构建 (Trajectory Construction)**: 负责将推理结果（Tokens, Logprobs）与外部奖励（Rewards）组合成 `Trajectory` 字典。
4.  **动态拒绝 (Dynamic Rejection)**: 工作流可以返回 `None` 来主动舍弃那些由于生成失败或格式错误而无法用于训练的轨迹。

## 核心接口说明

### `arun_episode(engine, data)`
这是工作流中唯一必须实现的异步方法。
- **`engine` (InferenceEngine)**: 推理引擎实例，提供 `generate()` 方法。
- **`data` (dict)**: 输入数据，通常包含 `input_ids`（Prompt）。
- **返回值**: 
    - `dict[str, Any]`: 一个包含所有训练必需字段（如 `input_ids`, `rewards`, `loss_mask`）的字典。
    - `None`: 表示舍弃该样本。

## 典型实现 (以推理强化学习为例)

AReaL 内置了多种工作流（如 `areal/workflow/rlvr.py`），其 `arun_episode` 通常执行以下步骤：
1.  **发送生成请求**: 调用 `engine.generate(input_ids, ...)`。
2.  **计算奖励**:
    - **Outcome Reward**: 针对数学或代码等客观任务，通过外部判题器（Checker）计算。
    - **Format Reward**: 检查模型是否遵循了特定的思考格式（如 `<thought>` ... `<answer>`）。
3.  **构建 Trajectory**:
    - 将 `prompt_ids` 和 `completion_ids` 拼接成完整的 `input_ids`。
    - 为每个 Token 计算 `loss_mask`（通常 Prompt 部分不计算 Loss）。
    - 将计算出的总奖励广播或分摊到各个 Token 上（如 `rewards` 序列）。

## 关键代码段 (伪代码实现逻辑)

```python
class MyWorkflow(RolloutWorkflow):
    async def arun_episode(self, engine, data):
        # 1. 异步采样
        response = await engine.generate(data['input_ids'], ...)
        
        # 2. 如果生成失败，主动舍弃
        if not response: return None
        
        # 3. 计算奖励 (外部函数)
        reward = calculate_reward(response.text, data['answer'])
        
        # 4. 构建轨迹字典 (AReaL 核心格式)
        return {
            "input_ids": concat(data['prompt'], response.ids),
            "attention_mask": ...,
            "rewards": construct_reward_tensor(reward),
            "loss_mask": ... # 仅 completion 部分为 1
        }
```

## 设计亮点
- **高度灵活性**: 支持从最简单的 SFT 数据生产到最复杂的 Agentic RL 训练。
- **逻辑解耦**: 将“如何采样”与“如何训练”完全解耦，用户只需关注业务逻辑。
- **内置验证**: 与 `WorkflowExecutor` 配合，可以自动校验工作流产出数据的格式正确性。

---
*注：`RolloutWorkflow` 是 AReaL 扩展性的灵魂，它允许用户轻松定制各种复杂的强化学习场景。*
