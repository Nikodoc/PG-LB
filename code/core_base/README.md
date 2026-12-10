# UCF-MAS 完整方案仿真

该目录实现论文第 3–4 章的闭环：完整轨迹分割、三成员 GRU 概率模型训练、负二项到达头、高斯状态/结果头、关键风险头、多步滚动损失、后续策略蒸馏、配对反事实采样、独立误差校准、不确定性与 QoS 门控、顺序桶级动作、邻居计划交换复核、信用约束策略表编译，以及 CPU/DPU 逐请求离散事件执行。

模型使用 PyTorch 训练，权重保存为 `artifacts/model_release/gru_0.npz`–`gru_2.npz`，在线仿真由纯 NumPy 推理。测试会逐张量核对 PyTorch 与 NumPy 的输出。

## 五组实验

1. 完整 UCF-MAS（模型 + 门控 + 编译 + DPU）与 CPU Local/P2C/Greedy 端到端调度性能。
2. 相同策略表、资源信用和外生请求下的 CPU/DPU 匹配对比。
3. 4/8/12/16/20 节点集群规模鲁棒性。
4. 六档突发系数下的突发负载鲁棒性。
5. 同状态、同外生随机量的 full/no-uncertainty/no-gate 门控审计；该组使用 12 个连续测试种子。

实验统计单位是随机种子，每组保留全部正负结果。调度主实验和规模实验比较完整 UCF-MAS/DPU 与传统软件调度器/CPU；实验 2 和 4 另行隔离 DPU 路径贡献。这些是合成离散事件仿真，不是物理 DPU 测量。

## 运行

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m experiments.collect --output artifacts/data_factorial
.venv/bin/python -m experiments.train --data artifacts/data_factorial --output artifacts/model_release --epochs 30
.venv/bin/python -m experiments.freeze --data artifacts/data_factorial --model artifacts/model_release
.venv/bin/python -m experiments.calibrate --model artifacts/model_release --output artifacts/calibration_narrow --seeds 3
.venv/bin/python run.py --model artifacts/model_release --calibration artifacts/calibration_narrow --output results/new_run --seeds 6
.venv/bin/python reporting/publish.py results/new_run
.venv/bin/python -m unittest discover -s tests -v
```

发布目录 `results/final_delivery/publication/` 只包含 5 个三线表数据 CSV 和 15 张独立英文 PNG；图中不绘制误差棒。原始结果、逐请求日志、决策记录、编译表和种子配置在 `results/final_delivery/`。论文第五章未修改。

## 附加架构对比实验

`architecture` 组在 8/16/24 节点下比较 Local、分布式 PG-LB、使用即时状态的集中式 PG-LB（Central-Fresh），以及受 1 ms 激活预算约束的集中式 PG-LB（Central-Budgeted）。各方法复用同一请求轨迹、预测模型、门控参数、候选空间、资源信用和 DPU 执行路径。该实验中的控制时延和消息数来自配置的控制开销模型，不代表物理网络与硬件实测值；Central-Fresh 是同一 PG-LB 逻辑下的即时状态集中协调基线，并非全局最优预言机。

```bash
.venv/bin/python run.py --model artifacts/model_release --calibration artifacts/calibration_narrow --output results/architecture_comparison --seeds 6 --seed-start 28000 --workers 3 --groups architecture
.venv/bin/python reporting/publish_architecture.py results/architecture_comparison 'release_bundle/UCF-MAS_完整方案仿真_五组实验/results/publication'
```

原始结果写入 `results/architecture_comparison/06_architecture/`，六张英文图和两张汇总 CSV 写入上述论文发表图片目录。
