# AReaL 系统核心概念

本文档介绍了 AReaL 系统的核心设计哲学，通过“名词、动词、引擎、点火钥匙”四个维度来理解其功能。

## 1. 名词 (Nouns) - 系统中的核心实体

| 名词 | 描述 |
| :--- | :--- |
| **Episode (回合)** | RL 训练的一个基本单位。包含从 Prompt 生成 Completion、计算 Reward 到形成 Trajectory 的过程。 |
| **Trajectory (轨迹)** | 一个 Episode 产生的完整数据，包括 Input IDs, Attention Mask, Logprobs, Rewards, Values 等。 |
| **Workflow (工作流)** | 定义了如何生成 Trajectory 的逻辑。可以是简单的 Single-turn 生成，也可以是复杂的 Multi-turn Agent 交互。 |
| **Staleness (陈旧度/过期度)** | 异步训练特有的概念。指 Rollout 采样时使用的模型版本与当前训练模型版本之间的差异（Off-policyness）。 |
| **Allocation Mode (分配模式)** | 资源分配策略，定义了哪些 GPU 用于训练（Train），哪些用于推理（Gen/Rollout）。 |
| **Controller (控制器)** | 在 Single-controller 模式下，负责调度远程 Worker 的中心节点。 |

## 2. 动词 (Verbs) - 系统中的核心动作

| 动词 | 描述 |
| :--- | :--- |
| **Rollout (采样)** | 使用推理引擎根据 Prompt 生成回复并构建 Trajectory。在 AReaL 中这是异步进行的。 |
| **Step (更新)** | 执行一次梯度下降，更新模型参数，增加模型版本号。 |
| **Wait (等待)** | 训练循环等待足够的异步采样数据返回，以便开始下一轮训练。 |
| **Update Weights (权重更新)** | 将训练好的最新参数同步到推理引擎中。支持 Disk（磁盘）和 XCCL（网络）两种方式。 |
| **Pause/Resume (暂停/恢复)** | 在更新权重或保存 Checkpoint 时暂停异步采样，完成后恢复。 |

## 3. 引擎 (Engines) - 系统动力来源

AReaL 的强大之处在于其解耦的引擎架构：

*   **Training Engine (训练引擎)**: 负责反向传播和参数更新。
    *   `FSDPEngine`: 基于 PyTorch FSDP2，支持大规模并行训练。
    *   `MegatronEngine`: 基于 NVIDIA Megatron-LM。
*   **Inference Engine (推理引擎)**: 负责高效生成。
    *   `RemoteSGLangEngine`: 使用 SGLang 作为后端，支持 Fast Weight Update。
    *   `RemotevLLMEngine`: 使用 vLLM 作为后端。
*   **Workflow Engine (工作流引擎)**: `WorkflowExecutor` 负责编排 Rollout 任务，管理异步队列。

## 4. 点火钥匙 (Ignition Key) - 如何启动系统

系统的启动通常从 `examples/` 下的脚本开始，例如 `examples/math/gsm8k_rl.py`。

**启动流程简述：**
1.  **加载配置**: 解析 YAML 或命令行参数（`load_expr_config`）。
2.  **初始化 Trainer**: 创建 `PPOTrainer` 实例。此时会根据配置初始化训练引擎、推理引擎和调度器（Scheduler）。
3.  **启动训练**: 调用 `trainer.train(...)`。
4.  **进入异步循环**: 
    *   `WorkflowExecutor` 开始向推理引擎推送任务。
    *   训练主循环从 `WorkflowExecutor` 获取（Prepare）已经完成的 Batch 数据。
    *   执行 PPO 更新，并周期性触发权重同步。

---
*注：AReaL 的设计目标是“全异步”，这意味着采样（Rollout）和训练（Update）在时间线上是重叠的，通过 `StalenessManager` 控制两者之间的步调差。*
