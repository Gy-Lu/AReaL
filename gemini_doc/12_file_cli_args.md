# 10. CLI Configurations - 系统的神经网络配置

`CLI Configurations` 是 AReaL 系统的“控制中心”。它定义了从训练算法、并行策略到推理引擎参数的所有配置结构。AReaL 使用 `dataclasses` 结合 `OmegaConf` (Hydra) 来实现类型安全且灵活的配置管理。

## 文件路径
`areal/api/cli_args.py`

## 主要功能
实现了一个 **层次化、类型安全的配置体系**。
1.  **算法参数**: 如 PPO 的 `kl_ctl`, `eps_clip`；GRPO 的 `group_size`。
2.  **并行策略**: 定义 `AllocationMode`（DP/MP/PP/SP 比例）。
3.  **引擎配置**: 分别定义 `FSDPEngineConfig`, `MegatronEngineConfig`, `vLLMConfig`, `SGLangConfig`。
4.  **硬件调度**: 定义 `SchedulingSpec`，包含 CPU/GPU/Memory 需求，供 Launcher 在 Slurm/Ray 上申请资源。
5.  **异步控制**: 定义 `InferenceEngineConfig` 中的 `max_head_offpolicyness` 等陈旧度控制参数。

## 核心配置类分析

### 1. `PPOConfig` (主配置类)
- 包含了 PPO 训练所需的所有子配置：
    - `actor`: `PPOActorConfig` (模型路径、学习率、PPO 超参)。
    - `critic`: `PPOCriticConfig` (Baseline 模型配置)。
    - `rollout`: `InferenceEngineConfig` (采样控制)。
    - `gconfig`: `GenerationHyperparameters` (推理时的 Temperature, Top-P 等)。

### 2. `AllocationMode` (资源分配)
- 这是一个非常关键的字符串或对象，用于描述 GPU 如何在“训练”和“推理”之间分配。
- 例如：`train_backend=fsdp,gen_backend=sglang,train_tp=1,gen_tp=4`。

### 3. `GenerationHyperparameters`
- 定义了模型生成的具体行为。
- **亮点**: 提供 `to_openai_args_dict()` 方法，方便将内部参数无缝转换为 OpenAI SDK 兼容的格式，这对于 Agentic RL 极其有用。

### 4. `SchedulingSpec` (调度规约)
- 描述了一个容器或任务的资源画像。
- `image`: 指定容器镜像。
- `cpu`/`gpu`/`mem`: 资源申请指标。
- `env_vars`: 注入环境变量。

## 配置加载流程 (load_expr_config)

1.  **读取 YAML**: 从 `examples/` 目录下的配置文件加载基础值。
2.  **命令行覆盖**: 支持通过 `hydra` 风格的语法在命令行修改任何深层参数（如 `actor.lr=1e-5`）。
3.  **结构化校验**: 使用 `to_structured_cfg` 将无类型的 `DictConfig` 转换为强类型的 `dataclass` 实例。

## 关键代码段 (配置继承逻辑)

```python
@dataclass
class PPOConfig(BaseExperimentConfig):
    gconfig: GenerationHyperparameters = field(...)
    rollout: InferenceEngineConfig = field(...)
    actor: PPOActorConfig = field(...)
    ref: PPOActorConfig | None = field(default=None)
    critic: PPOCriticConfig | None = field(default=None)
```

## 设计亮点
- **类型安全**: 所有的参数都有明确的类型声明和 Help 说明，极大减少了由于拼写错误导致的运行时故障。
- **解耦设计**: 推理后端（SGLang/vLLM）和训练后端（FSDP/Megatron）的配置相互独立，可以任意组合。
- **极致灵活**: 支持多级嵌套和列表配置，能够描述复杂的集群拓扑。

---
*注：`CLI Configurations` 确保了 AReaL 系统的严谨性，使得大规模实验的参数管理变得井然有序。*
