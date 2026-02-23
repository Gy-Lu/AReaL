# 4. FSDPEngine - PyTorch FSDP2 训练后端

`FSDPEngine` 是 AReaL 的核心训练后端之一，它基于 PyTorch FSDP2 实现大规模模型并行训练。相比于传统的 FSDP，它在并行策略（ND-Parallelism）、性能优化和内存管理方面有显著增强。

## 文件路径
`areal/engine/fsdp_engine.py`

## 主要功能
实现了一个 **高性能、分布式、可配置** 的训练引擎。它负责：
1.  **并行化策略 (ND-Parallelism)**: 支持 DP (Data Parallel) + SP (Sequence Parallel) + TP (Tensor Parallel) 的混合并行。
2.  **模型管理**: 负责模型的加载（Huggingface/DCP）、LoRA 包装、Dropout 禁用等。
3.  **计算流水线**: 实现 PPO Actor/Critic 的 Forward, Backward, Logp 计算。
4.  **权重同步 (Weight Update)**: 提供从 GPU 训练模型到推理端的高速参数同步。
5.  **内存优化**: 集成 `torch_memory_saver` 支持 Offload，并支持 FSDP2 的 `CPUOffloadPolicy`。

## 核心流程分析

### 1. 并行策略构建 (Parallel Strategy)
- 通过 `ParallelHelper` 构建 `DeviceMesh`。
- 将模型包装成 FSDP2 对象，并应用 SP (Ulysses) 和 TP。
- **Ulysses SP**: 专为长序列优化的序列并行方式，在 `FSDPEngine._prepare_mb_inputs` 中进行 Padding 和 Slicing。

### 2. 训练步 (Train Batch)
- **微批处理 (Micro-batching)**: 将 Batch 切分成 Micro-batches，并在 `MicroBatchList` 中管理 Padding 和 Mask。
- **正反向传播**: 在 `forward_backward_batch` 中循环处理 Micro-batches。
- **梯度裁剪与优化**: 在 `optimizer_step` 中调用 `fsdp2_clip_grad_norm`，并执行 `optimizer.step()`。

### 3. 权重更新 (Weight Update - 关键点)
- **分布式同步 (XCCL)**: 
    - AReaL 通过独立的 TCP Store 创建专门用于权重同步的进程组。
    - 在 `_update_weights_from_distributed` 中，将训练好的模型参数（Full Tensor）分片发送给推理端的进程。
    - **设计特点**: 同步过程支持分块（Bucket），防止单个大模型占用过多内存缓冲区。

### 4. 树状注意力支持 (Tree Attention - 创新点)
- 支持 `enable_tree_training`。
- 在 RL 推理中，多个 Sample 往往共享相同的前缀（Prefix）。Tree Attention 可以在 Forward 时将具有公共前缀的样本合并成树状结构，极大地减少冗余计算。

## 关键代码段 (权重同步逻辑)

```python
def _update_weights_from_distributed(self, meta: WeightUpdateMeta):
    # 1. 暂停推理端采样 (重要)
    if dist.get_rank() == 0:
        self.rollout_engine.pause_generation()

    # 2. 遍历参数并获取 Full Tensor
    for name, param in self._get_model_name_parameters():
        tensor = self._get_full_tensor(param) # FSDP2 获取全量权重
        
        # 3. 将参数分桶并广播给推理端
        if tensor_size + buffer_size > weight_chunked_mem_size:
            self._update_bucket_weights_from_distributed(meta, named_tensors)
            
    # 4. 恢复采样
    if dist.get_rank() == 0:
        self.rollout_engine.continue_generation()
```

## 设计亮点
- **高度集成**: 深度集成了 PyTorch 2.4+ 的 FSDP2 特性，保持了较好的原生生态兼容性。
- **性能卓越**: 通过 Ulysses SP 和高效的权重广播机制，AReaL 在千亿参数模型上的训练效率极高。
- **灵活性**: 通过简单的配置即可切换 DP/SP/TP 比例，适应不同规模的显存环境。

---
*注：`FSDPEngine` 是 AReaL 的动力心脏，它将海量数据转化为模型的知识。*
