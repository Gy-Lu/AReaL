# 1. PPOTrainer.train() - 训练主循环控制器

`PPOTrainer.train()` 是 AReaL 系统最核心的方法，负责编排整个异步强化学习训练过程。

## 文件路径
`areal/trainer/rl_trainer.py`

## 主要功能
实现了一个 **全异步 PPO 训练循环**。它不仅处理梯度更新，还与 `WorkflowExecutor` 协作管理异步采样，并负责模型版本控制、参数同步、模型保存和评估。

## 核心流程分析

### 1. 训练初始化 (Initialization)
- **恢复训练 (Recover)**: 检查是否有 checkpoint，恢复 `global_step`, `epoch` 和模型状态。
- **代理启动 (Proxy Started)**: 如果使用非 `RolloutWorkflow` (如 AgentWorkflow)，会延迟启动代理服务以便与推理后端通信。

### 2. 主循环 (Training Loop)
对于每一个 `global_step`:
1.  **准备数据 (Prepare Batch)**:
    - 调用 `actor.prepare_batch(...)`。
    - 实际上通过 `WorkflowExecutor` 获取异步采样的轨迹数据。这一步是阻塞的，直到 `WorkflowExecutor` 收集齐一个完整的 Batch。
2.  **计算 Value (Compute Values)**:
    - 如果配置了 Critic 网络，计算当前轨迹的 Baseline Value。
3.  **重新计算 Logprobs (Recompute Logp)**:
    - 用于计算 PPO 的 Importance Sampling Ratio。对于采样时的旧模型版本和当前训练版本不一致的情况尤为重要。
4.  **计算优势 (Compute Advantages)**:
    - 基于 Reward 和 Value 计算 GAE 或其他形式的 Advantage。
5.  **模型更新 (PPO Update)**:
    - 调用 `actor.ppo_update(adv_batch)`。
    - 调用 `critic.ppo_update(adv_batch)`（如果存在）。
    - 更新模型参数和优化器状态。
6.  **暂停采样与参数同步 (Pause & Weight Sync)**:
    - 调用 `rollout.pause()` 暂停异步采样。
    - 调用 `actor.update_weights(weight_update_meta)` 将最新参数同步给推理端。
    - **更新版本号**: `global_step + 1` 成为新的模型版本。
    - 调用 `rollout.resume()` 恢复采样。
7.  **保存、评估与日志 (Save, Eval, Log)**:
    - 定期保存 Huggingface 格式或 DCP 格式的模型。
    - 运行评估工作流。
    - 将统计数据（如 Reward, Loss, Throughput）提交给 `StatsLogger` (WandB/TensorBoard)。

## 关键代码段 (伪代码逻辑)

```python
for global_step in range(start_step, max_steps):
    # 1. 获取异步数据 (Prepare Batch)
    rollout_batch = self.actor.prepare_batch(...)
    
    # 2. 计算各项指标
    rollout_batch["values"] = self.critic.compute_values(rollout_batch)
    adv_batch = self.actor.compute_advantages(rollout_batch)
    
    # 3. 梯度更新
    self.actor.ppo_update(adv_batch)
    self.critic.ppo_update(adv_batch)
    
    # 4. 参数同步 (关键点)
    self.rollout.pause()
    self.actor.update_weights(self.weight_update_meta)
    self.rollout.set_version(global_step + 1)
    self.rollout.resume()
    
    # 5. 辅助操作
    self._save_hf(...)
    self._evaluate(...)
    self._export_and_commit_stats(...)
```

## 设计亮点
- **版本解耦**: 采样和更新在逻辑上是并行的，通过版本号控制 Off-policyness。
- **全异步设计**: 通过 `prepare_batch` 隐藏了采样延迟，极大地提高了 GPU 利用率。
- **可扩展性**: 支持多种权重更新模式（Disk/XCCL）和多样的 Workflow。

---
*注：`PPOTrainer` 是 AReaL 的中枢，理解它就理解了系统是如何转动起来的。*
