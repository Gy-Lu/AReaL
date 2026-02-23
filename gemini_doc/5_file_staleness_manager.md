# 3. StalenessManager - 陈旧度管控逻辑

`StalenessManager` 是 AReaL 系统在异步 RL 训练中控制“采样-训练”步调的核心组件。它确保采样的轨迹数据不会因模型版本过旧（Off-policy 过大）而导致训练不稳定。

## 文件路径
`areal/infra/staleness_manager.py`

## 主要功能
实现了一个 **基于版本号的资源配额管理器**。它通过计算训练端模型版本与采样端版本之间的差异，决定当前是否可以发起更多的采样请求。

## 核心算法分析

### 1. 陈旧度定义 (Staleness Definition)
在 AReaL 中，`Staleness` 被定义为：
`Staleness = CurrentTrainVersion - RolloutSampleVersion`

### 2. 容量计算公式 (Capacity Calculation)
`StalenessManager.get_capacity()` 是最重要的函数。它同时考虑了两个约束：
- **并发约束 (Concurrency Limit)**: `max_concurrent_rollouts` - `running_rollouts`
    - 防止同时运行的推理任务过多，超过推理引擎（如 vLLM/SGLang）的承载能力。
- **陈旧度约束 (Staleness Limit)**: `(max_staleness + current_version + 1) * consumer_batch_size` - `(accepted + running_rollouts)`
    - 这是核心的 Off-policy 控制公式。
    - **原理**: 如果采样的速度远快于训练消耗的速度，那么后续产生的数据在被用于训练时，由于训练版本已经提升了很多，这些数据的 `Staleness` 就会超过 `max_staleness`。
    - 该公式通过限制当前在途（Running）和已完成但未消耗（Accepted）的样本总量，确保它们被训练消耗时，版本差异仍旧在可接受范围内。

### 3. 状态追踪 (State Tracking)
它通过 `RolloutStat` 维护以下计数器（线程安全）：
- **`enqueued`**: 在本地队列中等待提交给推理后端的任务数。
- **`running`**: 已经提交给推理后端且尚未返回结果的任务数。
- **`accepted`**: 已成功返回结果且通过过滤，等待训练循环读取的任务数。
- **`rejected`**: 已返回结果但被过滤掉的任务数。

## 关键代码段 (核心公式逻辑)

```python
def get_capacity(self) -> int:
    with self.lock:
        current_version = self.version_provider.get_version()
        
        # 1. 计算并发可用容量
        concurrency_capacity = self.max_concurrent_rollouts - self.rollout_stat.running

        # 2. 计算陈旧度可用容量
        ofp = self.max_staleness
        sample_cnt = self.rollout_stat.accepted + self.rollout_stat.running
        consumer_bs = self.consumer_batch_size
        
        # 公式: (允许的最大陈旧步数 + 当前版本 + 1) * 每个训练步消耗的 batch_size - 当前存量样本
        staleness_capacity = (ofp + current_version + 1) * consumer_bs - sample_cnt

        # 返回两者的最小值
        return min(concurrency_capacity, staleness_capacity)
```

## 设计亮点
- **预测性控制**: 该公式具有前瞻性，它限制的是“采样完成时”的版本状态，而不是“采样开始时”的状态。
- **训练稳定性**: 通过对 `max_staleness` 的物理限制，AReaL 能够保证异步 PPO 训练在数学上的收敛性与同步训练相当。
- **轻量级**: 它不涉及繁重的数据搬运，仅通过计数器和锁实现，是极高性能的调度核心。

---
*注：`StalenessManager` 是 AReaL 异步架构的“制动器”，防止系统在高速采样中跑偏。*
