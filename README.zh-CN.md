# Go2 废墟智援｜可复现 MuJoCo 导航

[English](README.md) · [实验和失败分析](docs/RESULTS.md) · [资产许可](docs/ASSETS.md)

本项目是面向四足机器人的灾害环境导航研究原型。本独立公开版本由自研导航模块、公开 Go2 MJCF 物理模型、第三方已开源的 PPO 运控策略组成，未将原私有比赛模型、场景和日志重新公开。

## v0.4 低层碎石运控与触地故障诊断

- 原生50 Hz重放24个基线试例：停滞与非足端承载性碰撞有关，跌倒与足端滑移/非足碰撞同时出现；不把相关性写成已证实根因。
- 新235维地形测距参考策略，同协议混合场景9/24→15/24、跌倒6→2、不规则1/8→5/8，但越界增加，不替换默认。
- **92,160步实际 PPO 训练**：足端空间学习成功2/18→7/18、非足接触载荷28.07→10.14N，跌倒略增加；整层 actor 迁移 PPO 2/18→8/18、跌倒8→2，越界增加；保留所有失败结果和默认冻结基线。
- [完整报告](docs/V04_RESULTS.md) · [6份数值模型](models/README.md) · [50Hz诊断数据](evidence/terrain_v04_contact_traces.csv.gz) · [训练轨迹](datasets/README.md) · [原生碎石仿真视频](assets/terrain_v04_demo.mp4)。

![原生不规则碎石仿真](assets/terrain_v04_poster.png)

## v0.3 泛化与风险约束

- **纯学习高层 GRU 新测试合计 40/40**（旋转/多障碍24/24、强测距噪声8/8、原场景族新种子8/8）。同批 v0.2 BC 37/40、纠错39/40，规则对照40/40；冻结公开 PPO 底层运控不变。
- 双视角近地深度：同批高噪声、遮挡测试中不安全误接受 **2.98%→1.49%**，整体点估计达标；安全召回 45.57%→39.86%，最差场景2.91%、Wilson上界2.53%，非部署安全证明。
- 碎石增加不规则/偏转/高度扰动，369次训练和验证；风险约束拒绝验证或独立测试退化候选，仍保留冻结运控基线。
- [完整报告](docs/V03_RESULTS.md) · [权重](models/README.md) · [无损轨迹数据分片](datasets/README.md) · [原生仿真视频](assets/nav_v03_demo.mp4)。

![新型旋转多障碍自主导航](assets/nav_v03_poster.png)

## v0.2 第二阶段：连续指令 GRU 与近地感知

- **纯学习高层导航从同一批新测试的 0/18 提升至 17/18**；新噪声压力测试 6/6。GRU 直接输出连续速度，不在高层推理时使用 A*、绕障规则和障碍掩码；仍使用公开冻结 PPO 底层运控，对照规则策略为 18/18。
- 近地深度和正则化支撑感知：同一批全新测试安全召回 64.49%→88.82%，压力条件 42.28%→68.64%，压力误接受 3.08% 仍超限。
- 碎石物理射线替换高度 oracle；前馈平滑调速方案混合地形 7/16→10/16，跌倒 3→4，因此仍不替换冻结基线；保留其他失败候选。
- [第二阶段完整结果](docs/V02_RESULTS.md) · [权重下载](models/README.md) · [原生闭环视频](assets/nav_v02_demo.mp4) · [训练数据](datasets/README.md)。所有结果是仿真，非真机。

![v0.2 直接学习导航](assets/nav_v02_poster.png)

## v0.1 自研模型与闭环实验

- 无预置全局地图的 GRU 混合导航：18/18 成功，未见布局 9/9；纯 GRU 0/18，对照启发式亦为 18/18。混合方法仍依赖确定性避障和目标跟踪。
- 支撑感知：2,592 帧 RGB/LiDAR + 576 帧额外独立测试；校准后不安全误接受 11/502，安全召回仅 7.22%，尚不可用作唯一安全门控。
- 碎石运控：修正机体坐标系后，残差固定场景成功 2/6→4/6，扰动场景 6/6→4/6，总计仍为 8/12，跌倒增加。
- [完整结果/失败分析](docs/V01_RESULTS.md) · [8 份自研权重及模型卡](models/README.md) · [训练数据](datasets/README.md) · [真实仿真回放](assets/nav_v01_demo.mp4)。均为仿真，非真机实验。

![未见布局闭环回放](assets/nav_v01_poster.png)

## 自研训练与论文技术路线

已恢复原比赛自研训练源码：RGB+LiDAR 支撑分类、GRU 行为克隆、DAgger 式纠错、残差 PPO、Net2Net 扩容、循环状态部署与 GIoU 目标框优化。公开场景新采集465帧，实际跑通感知训练200步、GRU 100次更新和残差PPO 2,048步环境交互。具体论文、数据与失败结果见[训练说明](docs/RESEARCH_TRAINING.md)。

## 实验结果

| 场景 | 直达目标 | A* 路径跟踪 |
|---|---:|---:|
| 平地 | 3/3 | 3/3 |
| 单障碍 | 0/3 | 3/3 |
| 交错障碍 | 0/3 | 3/3 |
| 凸起碎石条带 | 0/3 | 0/3 |
| 合计 | 3/12 | **9/12** |

4种场景、3个扰动种子、2种方法，共24次原生 MuJoCo 物理实验。A* 使用已知地图与仿真定位（oracle），而非视觉/LiDAR自主建图；对比控制台使用相同公开 PPO。6次碎石实验全部发生跌倒，故不宣称复杂废墟通行已解决。另有27项独立离线测试全部通过。

[实际 MuJoCo 演示视频：成功绕障与碎石失败](assets/demo.mp4)

![MuJoCo 绕障演示](assets/demo_poster.png)

## 运行

```bash
python -m pip install -r requirements-sim.txt
python -m unittest discover -s tests -p "test_astar_dwa_navigation.py" -v
python -m unittest discover -s tests -p "test_real_robot*.py" -v
python -m benchmark.fetch_assets
python -m benchmark.physics_benchmark --output benchmark_runs/results.json
```

固定上游版本和 SHA-256，首次自动下载约29 MB Go2 与运控模型。第三方资产保持 BSD-3-Clause，项目源码 Apache-2.0。无真机执行接口。
