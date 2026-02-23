# 2. WorkflowExecutor - 异步采样调度核心

`WorkflowExecutor` 是 AReaL 实现“全异步”采样的核心模块。它负责将训练任务中的采样需求（Rollout Request）分发给后端的推理引擎，并收集生成的轨迹数据。

## 文件路径
`areal/infra/workflow_executor.py`

## 主要功能
实现了一个 **生产者-消费者** 模式的采样管理器。它通过维护内部任务队列和陈旧度约束（Staleness Control），协调推理引擎与训练循环之间的步差。

## 核心流程分析

### 1. 任务提交 (Submit)
- 调用 `submit(...)`。
- 将采样请求（Prompt Data + Workflow）封装成 `_RolloutTaskInput`。
- 任务进入 `BatchTaskDispatcher` 的待处理队列。
- **任务 ID 生成**: 每个任务拥有唯一的 `task_id`，用于在全系统中追踪。

### 2. 批量处理 (Prepare Batch)
- 训练循环调用 `prepare_batch(...)`。
- `WorkflowExecutor` 会持续向后端的 `InferenceEngine` 推送任务，直到填满配置的并行采样窗口（Max Concurrent Rollouts）。
- 这是一个阻塞调用，直到收集到满足 Batch Size 数量的有效轨迹。
- **无限循环**: 通过 `cycle_dataloader` 确保输入源不断流，从而维持异步流水线的饱和。

### 3. 结果验证与过滤 (Validation & Filtering)
- 在 `arun_episode` 完成后，`WorkflowExecutor` 会：
    - **格式校验**: 确保返回的轨迹数据符合 AReaL 要求的 Tensor 格式（如 `input_ids`, `rewards` 等）。
    - **自定义过滤**: 调用 `should_accept_fn`（动态过滤函数），决定该条轨迹是否由于质量、内容或安全性等原因被舍弃。
    - **统计更新**: 如果接受，调用 `StalenessManager.on_rollout_accepted()`；如果拒绝，调用 `on_rollout_rejected()`。

### 4. 离线转储 (Dumping)
- 支持将生成的轨迹异步转储为 `.jsonl` 文件，便于事后分析和重现。

## 关键代码段 (伪代码逻辑)

```python
class WorkflowExecutor:
    def prepare_batch(self, dataloader, workflow, ...):
        # 1. 启动数据生成器 (Cycle Dataloader)
        if not hasattr(self, "data_generator"):
            self.data_generator = task_input_generator()

        # 2. 调用分发器进行主动提交与等待结果
        results = self.dispatcher.active_submit_and_wait(
            self.data_generator, 
            batch_size=dataloader.batch_size, 
            dynamic_bs=dynamic_bs
        )

        # 3. 提取有效轨迹并返回
        return [r.trajectory for r in results if r is not None]
```

## 设计亮点
- **分层解耦**: `WorkflowExecutor` 处理业务逻辑（格式检查、轨迹存储），`BatchTaskDispatcher` 处理底层的多线程和队列控制。
- **并发控制**: 通过 `StalenessManager` 自动计算当前模型版本下允许的最大采样量，防止产生过于陈旧（Off-policy 过大）的数据。
- **异常恢复**: 在后台线程中捕获任务执行中的异常，并在主训练循环中通过 `_check_thread_exception` 快速报错，避免静默失败。

---
*注：`WorkflowExecutor` 的存在使得 AReaL 的推理和训练能够真正地在时间线上交织，是系统吞吐量领先的关键。*
