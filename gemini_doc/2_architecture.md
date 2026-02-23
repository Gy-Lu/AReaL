# AReaL 系统架构与调用图

本文档概述了 AReaL 的模块结构、主要组件之间的交互逻辑以及关键调用图。

## 1. 核心模块概览 (Module Map)

| 模块 | 功能说明 |
| :--- | :--- |
| **`areal/api/`** | 定义了系统通用的 API 接口（Engine, Workflow, Scheduler, CLI Args）。这是系统的“骨架”。 |
| **`areal/trainer/`** | 训练策略的具体实现。核心是 `PPOTrainer` (PPO) 和 `SFTTrainer` (SFT)。 |
| **`areal/infra/`** | 系统基础设施。包含 `WorkflowExecutor` (执行器), `StalenessManager` (陈旧度管理), `Scheduler` (调度器)。 |
| **`areal/engine/`** | 并行计算后端。分为训练后端 (`FSDP`, `Megatron`) 和推理后端 (`SGLang`, `vLLM`)。 |
| **`areal/workflow/`** | 内置的工作流实现。如 `RLVRWorkflow` (Reasoning & Verification) 和 `AgentWorkflow` (多步代理)。 |
| **`areal/infra/launcher/`** | 负责多进程、多节点的启动管理（Local, Slurm, Ray）。 |

## 2. 宏观架构图 (System Architecture)

```ascii
+-------------------------------------------------------------+
|                        Trainer (PPOTrainer)                 |
|  (主训练循环, 控制 Step, Save, Eval, Stats)                  |
+---------------------------+---------------------------------+
                            |
           +----------------v----------------+
           |        WorkflowExecutor         |
           |  (异步 Rollout 管理与数据生产)    |
           +----------------+----------------+
                            |
           +----------------v----------------+
           |        StalenessManager         |
           |  (控制 Rollout 与 Train 的步差)   |
           +----------------+----------------+
                            |
           +----------------v----------------+
           |        Inference Engine         |
           |   (vLLM / SGLang / Remote)      |
           +---------------------------------+

                      <--- 异步数据流 --->
                      <--- 同步参数流 (Weight Update) --->
```

## 3. 核心调用图 (Key Call Graph)

当执行 `trainer.train(workflow="...")` 时，核心调用链路如下：

1.  **`PPOTrainer.train()`** (训练循环入口)
    *   **`WorkflowExecutor.prepare_batch()`** (获取训练数据)
        *   `BatchTaskDispatcher.active_submit_and_wait()` (管理任务提交与结果等待)
            *   `Workflow.arun_episode()` (执行具体工作流，如推理、计算奖励)
                *   `InferenceEngine.generate()` (调用推理后端)
        *   `StalenessManager.get_capacity()` (检查采样窗口是否允许更多采样)
    *   **`FSDPEngine.train_batch()`** (执行梯度更新)
        *   `loss_fn()` (计算 PPO Loss)
        *   `optimizer_step()` (更新参数)
    *   **`FSDPEngine.update_weights()`** (同步参数到推理端)
        *   `WeightUpdateMeta` (定义同步协议，如 XCCL 或 Disk)
        *   `InferenceEngine.pause/resume()` (同步期间暂停采样)

## 4. 数据与版本控制 (Versioning)

AReaL 使用 `version` (版本号) 来追踪模型状态。

1.  **训练主循环** 每执行一次 `ppo_update`，模型版本 `V` 增加。
2.  **采样任务** 在版本 `V_rollout` 下进行。
3.  **陈旧度判定**: `Staleness = V_train - V_rollout`。
4.  **陈旧度约束**: `StalenessManager` 确保 `Staleness <= max_head_offpolicyness`。

---
*AReaL 通过这种高度解耦且基于版本号的控制机制，实现了极高吞吐量的异步 RL 训练。*
