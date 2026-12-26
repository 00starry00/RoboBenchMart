# RoboBenchMart · RUA

基于 RoboBenchMart 的零售场景移动操作工作区，包含 VLA、ReKep、RUA 三条路线的评测链路，以及 **RUA（Robot-Use Agent）** 的实现。

## 演示

**RUA · 4 连复合拣选任务（`PickNiveaFantaDuffNestleEnv`）**

![RUA 4 连复合拣选](demo/figures/demo_4item.gif)

### 同一任务上的三种范式

VLA（π0.5）、ReKep、RUA 在同一个未见布局拣选任务上的对比：

![VLA / ReKep / RUA 对比](demo/figures/three_paradigms_demo.gif)

## What is RoboBenchMart

RoboBenchMart 是面向零售场景的移动操作 benchmark：Fetch 移动机械臂在货架、商品和篮子/放置板之间完成拣选与搬运。任务包含移动底盘、7 自由度机械臂、夹爪、遮挡与窄货架，以及多商品复合任务（例如连续完成 4 个拣选子任务）。

本仓库在 ManiSkill / SAPIEN 上运行任务，并将三条技术路线放在同一任务体系下评测：

| 路线 | 核心思路 | 关键模块 |
|---|---|---|
| VLA | RGB + 本体状态 → 动作块策略 | π0.5 / Octo 评测客户端、action chunk 执行、复合任务进度统计 |
| ReKep | 关键点 + VLM 约束函数 → 位姿优化 → 运动规划 | DINOv2 关键点、约束生成、SubgoalSolver、mplib 执行 |
| RUA | LLM 工具编排 + 几何预检 + 确定性技能 | 场景扫描、抓取候选、IK/碰撞预检、抓取/放置技能、失败恢复、轨迹缓存 |

## RUA 方法

RUA 将高层任务决策与低层可靠执行分开：LLM 负责任务规划、抓取候选选择、失败诊断和恢复；底层几何技能负责预检和动作执行。

![RUA 架构](demo/figures/architecture.png)

- **LLM 层**：读取工具返回的结构化结果与场景图，选择工具和候选，失败时根据证据调整。
- **工具层**：`scan_scene`、`approach_object`、`plan_grasp_candidates`、`pick_object`、`place_at_goal`、`verify`、`write_notes`、`safe_recover`。
- **几何与运动规划**：TaskSpec 提供目标与放置点几何；候选抓取位姿经过 IK 与静态碰撞预检；使用 mplib 的 `plan_screw`、有界 IK、RRT 与分步 waypoint 规划；收臂/抬升使用关节空间 via 轨迹缓存减少重复规划。
- **执行与校验**：在 ManiSkill/SAPIEN 中执行，环境评估与最终校验确认复合任务完成进度。

## 本仓库的贡献

本仓库基于上游 RoboBenchMart 的仿真环境、资产与 benchmark 基础设施，主要增加/适配了以下内容：

- **RUA Agent**：`scripts/run_rua_agent.py`、`scripts/rua_agent/`
  - LLM 工具调用循环、上下文压缩与跨子任务笔记
  - 抓取候选生成、yaw 候选、圆柱体 neck/upper 选择
  - IK + 静态碰撞预检门控、底盘接近与预抓取位姿检查
  - 抓取/放置/收臂确定性技能，失败诊断与安全恢复
  - 关节空间 via 轨迹缓存（收臂与抬升）
- **TaskSpec 与通用 RUA 链路**：`scripts/run_rua.py`、`scripts/rua/`
  - `task_specs.py`：任务与目标/放置点几何解析
  - `runtime.py` / `toolbox.py`：通用 RUA 运行时与 ReKep 流水线衔接
- **ReKep 流水线**：`scripts/rekep_full_propose.py`、`scripts/rekep_full_keypoint_proposal.py`、`scripts/vlm_gen_constraints.py`、`scripts/rekep_full_execute.py`、`scripts/rekep_pick_to_basket.py`
  - DINOv2 关键点提议与实体绑定
  - VLM 生成 stage subgoal/path 约束函数
  - ReKep SubgoalSolver / PathSolver 与 mplib 低层执行
- **VLA 评测链路**：`scripts/eval_policy_client.py`、`scripts/eval_policy_composite_client.py`、`scripts/octo_server.py`
  - π0.5 / Octo 动作块推理客户端
  - 三路相机 + qpos 观测构造、复合任务 `success_length`
- **演示与文档**：`demo/` 中的 4 连、3 连、单任务 demo 以及三范式同任务对比

## Selected Results

公开仓库展示的是下列任务对应的代表性演示运行，用于展示系统能力，不是完整 benchmark 统计：

| 任务 | 方法 | 结果 |
|---|---|---|
| `PickNiveaFantaDuffNestleEnv`（4 连复合） | RUA | `success_length = 1.0` |
| `PickNiveaFantaStarsEnv`（3 连复合） | RUA | `success_length = 1.0` |
| `PickToBasketContNiveaEnv`（未见布局，单任务） | RUA | 成功 |
| 同一未见布局拣选任务 | VLA（π0.5） / ReKep / RUA | 三种方法均有成功演示，并排对比见上方 GIF |

说明：RUA 使用环境提供的 TaskSpec 几何信息；VLA / ReKep / RUA 的输入表示与执行方式不同，复现时请按各自脚本的参数运行。

## Quick Start

### 1. 环境准备

推荐 Linux + NVIDIA GPU，Python 3.10+。

```bash
git clone https://github.com/00starry00/RoboBenchMart.git
cd RoboBenchMart
pip install -r requirements.txt
```

还需要按上游 RoboBenchMart / ManiSkill 的说明安装 ManiSkill、SAPIEN、mplib 等依赖，并准备运行资产：

```bash
# 这些目录不随仓库分发，请放到仓库根目录（或通过参数/环境变量指定）
# assets/
# models/
# demo_envs/
```

常用环境变量：

```bash
export MS_ASSET_DIR=$HOME/.maniskill
export TORCH_HOME=$HOME/.torch
export DEEPSEEK_API_KEY=...          # 或 OPENAI_API_KEY / GEMINI_API_KEY
# 如使用 NVIDIA Vulkan，按本机路径设置：
# export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
```

ReKep 相关脚本需要外部 ReKep 依赖。推荐将 ReKep 检出到本仓库同级目录 `../ReKep`，或设置：

```bash
export REKEP_ROOT=/path/to/ReKep
```

### 2. 运行 RUA

```bash
python scripts/run_rua_agent.py --help

python scripts/run_rua_agent.py \
  --env-id PickNiveaFantaDuffNestleEnv \
  --scene-dir demo_envs/composite_pick_to_basket \
  --model deepseek-flash \
  --llm-provider auto \
  --exec-backend direct \
  --save-video
```

输出默认写入仓库下的 `outputs/rua_agent_runs/`，包含 `result.json`、`trace.jsonl`、`transcript.txt` 与可选视频。

### 3. 其他入口

```bash
# 通用 RUA / ReKep 流水线
python scripts/run_rua.py --help

# ReKep 完整链路（需先准备 ReKep 依赖）
python scripts/rekep_full_propose.py --help
python scripts/vlm_gen_constraints.py --help
python scripts/rekep_full_execute.py --help

# VLA 客户端（需先启动外部 policy server 或 scripts/octo_server.py）
python scripts/eval_policy_client.py --help
python scripts/eval_policy_composite_client.py --help
python scripts/octo_server.py --help
```

## 目录结构

```text
RoboBenchMart/
├── README.md
├── demo/                     # 演示 GIF、图片与视频
├── scripts/
│   ├── run_rua_agent.py      # RUA 入口
│   ├── rua_agent/            # RUA 运行时、工具调用与安全技能
│   ├── run_rua.py / rua/     # TaskSpec、通用 RUA 与 ReKep 流水线
│   ├── rekep_full_*.py       # ReKep 关键点、约束与执行
│   ├── vlm_gen_constraints.py
│   └── eval_policy_*.py      # VLA 评测客户端
├── dsynth/                   # 仿真环境与任务定义
├── conf/ · bash/ · notebooks/ · docs/tasks/
├── requirements.txt · LICENSE
└── assets/ · models/ · demo_envs/   # 本地资产，不随仓库分发
```

## 致谢

基于 [RoboBenchMart](https://github.com/emb-ai/RoboBenchMart)、ManiSkill / SAPIEN、mplib、π0 / π0.5 / Octo 与 ReKep。
