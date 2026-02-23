# 9. SlurmLauncher - 大规模集群任务分发器

`SlurmLauncher` 是 AReaL 在高性能计算（HPC）集群环境下，自动化管理和调度训练任务的工具。它能够将复杂的并行训练任务（包含训练节点和推理节点）一键提交到 Slurm 调度系统中。

## 文件路径
`areal/infra/launcher/slurm.py`

## 主要功能
实现了一个 **端到端的分布式任务生命周期管理器**。
1.  **自动配置解析**: 解析 `AllocationMode`，决定需要启动多少个推理服务器（LLM Servers）和多少个训练进程（Trainers）。
2.  **SBATCH 脚本生成**: 根据配置自动生成复杂的 Slurm 脚本，包含 `srun` 命令、容器（Apptainer）挂载、环境变量设置等。
3.  **异构任务调度**: 能够同时在集群中启动不同类型的任务（如 8 个 GPU 节点运行推理，16 个 GPU 节点运行训练），并确保它们之间网络互通。
4.  **服务发现 (Name Resolve)**: 通过 `wait_llm_server_addrs` 机制，让 Trainer 节点能自动获取并连接到已启动的推理服务器地址。
5.  **自动恢复 (Recover)**: 监控 Slurm 任务状态，如果发生超时或异常退出，支持根据配置自动重新提交任务并从上次的 Checkpoint 恢复训练。

## 核心流程分析

### 1. 资源规划 (Planning)
- 根据 `n_nodes` 和 `n_gpus_per_node` 计算总资源。
- 计算推理端所需的节点数 `n_backend_nodes`。
- 剩余节点分配给训练端 `trainer_n_nodes`。

### 2. 推理端启动 (`_build_llm_server_plan`)
- 提交一个 Job Array 运行 SGLang 或 vLLM 服务器。
- **多机推理**: 如果推理实例跨节点（如 70B 模型需要 2 节点 16 GPU 运行 TP），Launcher 会配置 `AREAL_SGLANG_MULTI_NODE_MASTER_ADDR` 等环境变量，确保推理后端能正确组网。

### 3. 训练端启动 (`_build_trainer_cmds`)
- 在训练节点上使用 `torchrun` 启动分布式训练。
- **主节点发现**: 自动获取 Slurm 分配的第一个节点的 IP 作为 `MASTER_ADDR`。

### 4. 任务监控 (Waiting)
- 调用 `launcher.wait()` 持续轮询 `squeue`。
- **异常处理**: 如果检测到 `FAILED` 或 `CANCELLED` 状态，立即杀死所有相关任务并触发 Recover 逻辑。

## 关键代码段 (脚本模板化)

```python
sbatch_options = [
    f"--job-name={self.slurm_name(job_name)}",
    f"--nodes={nodes}-{nodes}",
    f"--ntasks-per-node={ntasks_per_node}",
    f"--gres=gpu:{n_gpus_per_node}",
    # ...
]
# 生成 SBATCH 脚本并提交
sbatch_script = SBATCH_SCRIPT_TEMPLATE.format(
    sbatch_options=sbatch_options_str,
    srun_cmds=srun_cmds_str
)
subprocess.check_output(["sbatch", sbatch_file_path])
```

## 设计亮点
- **一键式部署**: 用户只需一份 YAML 配置，Launcher 负责处理所有底层的 Slurm 细节。
- **容器化支持**: 原生支持 Apptainer (Singularity)，解决了 HPC 环境下的库依赖问题。
- **强大的鲁棒性**: 完善的状态监控和自动重试机制，是大规模、长时间 RL 训练任务的必备保障。

---
*注：`SlurmLauncher` 极大地降低了在超算集群上运行 AReaL 的门槛，是科研人员和工程师的得力工具。*
