# Go2 废墟智援｜可复现 MuJoCo 导航

[English](README.md) · [实验和失败分析](docs/RESULTS.md) · [资产许可](docs/ASSETS.md)

本项目是面向四足机器人的灾害环境导航研究原型。本独立公开版本由自研导航模块、公开 Go2 MJCF 物理模型、第三方已开源的 PPO 运控策略组成，未将原私有比赛模型、场景和日志重新公开。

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
python -m unittest discover -s tests -v
python -m benchmark.fetch_assets
python -m benchmark.physics_benchmark --output benchmark_runs/results.json
```

固定上游版本和 SHA-256，首次自动下载约29 MB Go2 与运控模型。第三方资产保持 BSD-3-Clause，项目源码 Apache-2.0。无真机执行接口。
