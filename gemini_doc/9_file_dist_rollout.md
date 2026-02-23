# 7. DistRolloutCoordinator - 分布式采样协调器

`DistRolloutCoordinator` 是 AReaL 在多卡、多机分布式训练环境下，协调“训练进程”与“推理进程”之间数据交换的关键模块。它解决了分布式环境下的负载均衡和数据一致性问题。

## 文件路径
`areal/infra/dist_rollout.py`

## 主要功能
实现了一个 **分布式数据重分布与广播机制**。
1.  **冗余消除**: 只有每个 Data Parallel (DP) 组的 Head 节点负责发起采样任务，避免重复采样。
2.  **负载均衡 (Load Balancing)**: 在 DP 组内，根据采样的序列长度（Sequence Length）重新分配轨迹数据，确保各卡在训练时的计算量均衡。
3.  **多级广播**: 将 DP Head 节点收集到的数据广播到对应的 Model Parallel (MP) 或 Context Parallel (CP) 组的所有 rank。
4.  **同步屏障**: 通过分布式 Barrier 确保采样结果在所有训练节点上同步就绪。

## 核心算法分析

### 1. 轨迹重分布 (`redistribute_trajectories`)
- **全量收集**: 使用 `all_gather_tensor_container` 收集本 DP 组内所有卡产生的轨迹。
- **去除填充**: 删除轨迹中多余的 Padding，计算真实的有效 Token 长度。
- **最佳适应分配 (FFD Allocate)**: 使用 First-Fit-Decreasing 算法。
    - 将所有轨迹按长度从大到小排序。
    - 依次放入负载最轻的 Rank 容器中。
    - 结果：不同卡之间的 Token 总量差异最小化，提升并行训练效率。

### 2. 分布式协调流程
1.  **Step 1: 局部采样**: 仅 DP Head Rank 调用 `InferenceEngine` 获取结果。
2.  **Step 2: 数据搬运**: 将结果从 CPU 或远程推理端搬运到本地 GPU。
3.  **Step 3: DP 组内重分布**: 调用 `redistribute_trajectories` 进行负载均衡。
4.  **Step 4: MP/CP 组内广播**: 调用 `broadcast_tensor_container`。
    - **逻辑**: 由于模型并行（MP）的各卡需要相同的输入，因此必须将 DP 组内分配好的数据广播给同组的其他 MP Rank。

## 关键代码段 (协调逻辑)

```python
def _broadcast_and_redistribute_trajectories(self, trajectories):
    # 1. 在数据并行组内进行负载均衡分配
    if trajectories is not None:
        redist = redistribute_trajectories(
            trajectories, group=self.train_engine.data_parallel_group
        )
        batch = redist.data
    else:
        batch = None

    # 2. 同步所有 rank
    dist.barrier(group=self.train_engine.cpu_group)

    # 3. 将数据从 DP Head 广播到所属的 MP/CP 组
    batch = broadcast_tensor_container(
        batch,
        src_rank=self.train_engine.current_data_parallel_head(),
        group=self.train_engine.context_and_model_parallel_group
    )
    
    return batch
```

## 设计亮点
- **负载均衡感知**: 深刻理解 RL 训练中序列长度极度不均的特点，通过 FFD 算法显著降低了训练时的“木桶效应”。
- **网络优化**: 最小化了跨 Rank 的数据传输量，仅在必要时进行 Gather 和 Broadcast。
- **拓扑感知**: 适配了复杂的 3D 并行拓扑（DP+MP+PP），确保数据准确流向每一个计算单元。

---
*注：`DistRolloutCoordinator` 是 AReaL 分布式性能的守护者，确保了在大规模集群上的高效运行。*
