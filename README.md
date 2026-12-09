# MolOpt-Agent: 基于 PyTRIO 的药物分子多轮优化 Agentic RL

<div align="center">
  <img src="./docs/images/head.png" alt="MolOpt-Agent：零本地 GPU，用 PyTRIO 训练一个会调 RDKit 的药物分子优化 Agent" width="100%">
</div>

一个完整可运行、零本地 GPU 依赖的 **AI for Science × Agentic RL** 实战项目与教程。
通过 **PyTRIO**（云端 LoRA 采样与 PPO/GRPO 更新）+ **RDKit**（本地毫秒级药物化学工具引擎）+ **SwanLab**（指标与分子进化图实时追踪），训练 `Qwen/Qwen3.5-4B` 像药物化学家一样多轮诊断并优化先导化合物。

> **v1 最小闭环实测（`Qwen3.5-4B` · 20 步 PPO · 40 题 · PyTRIO 总花销 ¥13.52）**：
> `Valid Modified SMILES`: `5.0% → 90.0%`（合法分子率 `97.5%`） · `5 项全达标`: `2.5% → 15.0% (6×)` · `平均 Reward`: `-0.429 → +0.589` · `截断率`: `85.0% → 0.0%` · [SwanLab 完整曲线](https://swanlab.cn/@ZeyiLin/pytrio-molopt-agent/runs/7sdd2nl8) · [v1 完整图文教程](docs/tutorial.md)
>
> **v2 → v3.1 进阶实测（200 题严格未见 Bemis-Murcko 骨架 · 158 个全新骨架 · 0 骨架泄漏）**：
> `4B Base (6.0%) → 4B v2 (22.5%) → 27B Base (30.0%) → 27B v3 (32.0%) → 27B v3.1 (Reward +0.793 / 100% 合法) → 27B v3.1 @ Best-of-4`：**5 项全达标 `53.0%`（正常先导区 `75.0%`） · 平均 Reward `+0.884` · 平均 QED `0.811`** · [v2–v3.1 完整实验报告](docs/experiments_v2_v3.md)
>
> **v4 → v4.2 真实 3D 蛋白对接实测（Human EGFR `1M17` + AutoDock Vina 1.2.7 · 同口径 88 题未见骨架）**：
> `4B Base (13.6%) → 4B v4.1 Bo4 (40.9% / -8.20) → 27B Base Bo4 (52.3% / -8.35) → 27B v4.2 RL @ Best-of-4`：**7 项全达标 `58.0%` (`51/88` · `4.25×` 4B Base) · 3D 对接双达标 `72.7%` · 全集均值 `-8.424 kcal/mol` (`Δ=-1.34`) · 仅 `4.30` 次工具调用 · 两例严格全过直接超越上市药 Erlotinib（最强 `-10.24 kcal/mol`, `LE=0.445`）** · [v4–v4.2 EGFR 3D 对接报告](docs/experiment_v4_egfr_docking.md) · [v5 3D 残基反馈消融报告](docs/experiment_v5_pocket_ablation.md)

## 效果速览

<div align="center">
  <img src="./docs/images/benchmark_leaderboard.png" alt="MolOptBench 40 题四维性能榜单" width="100%">
</div>

*40 道盲测题的四维榜单：从 `Base → Step 10 → Step 20`，5 项全达标率、有效修改率、显著提 QED 比例与警示清除率全维度单调跃升。*

| <img src="./docs/images/before_after_same_molecules.png" alt="同一批测试分子 Before vs After" width="100%"> | <img src="./docs/images/conformer_3d_showcase.png" alt="3D 构象演化画廊" width="100%"> |
|:--:|:--:|
| **真实对照**：同一批未见分子，Base + RDKit 反复试探到超时截断，MolOpt-RL 在 3~4 轮内交出 5 项全绿的优化分子 | **3D 构象**：ETKDGv3 嵌入 + MMFF94 力场最小化后的范德华表面对比，看清「去苯环降脂溶」到底改变了什么形状 |

<div align="center">
  <img src="./docs/images/evolution_top1_zinc250k_00055.png" alt="zinc250k_00055 四轮 2D 进化过程" width="100%">
</div>

*逐帧慢放：MCS 骨架对齐 + 改动官能团高亮，每一轮「输入了什么 → 看到了什么 → 改了什么」一目了然（`QED 0.582 → 0.804`、`LogP 4.51 → 3.02`、`Reward = 1.000`）。*

## 训练动态与真实成本

<div align="center">
  <img src="./docs/images/swanlab_training_curves.png" alt="SwanLab 20 步 PPO 训练动态" width="100%">
</div>

*SwanLab 记录的 20 步训练动态：Reward 第 5 步转正并稳步抬升至 `+0.570`，有效分子率 `25% → 92%`，第 9~19 步退化组率连续保持 `0%`，Tanimoto 始终守在 `0.40` 防作弊红线之上。*

<div align="center">
  <img src="./docs/images/pytrio_cost_breakdown.png" alt="PyTRIO 真实账单与 Token 构成拆解" width="100%">
</div>

*真实账单拆解：20 步训练 ¥11.78 + 4 组 40 题评测 ¥1.74 = **¥13.52**；其中 87% 的 token 花在多轮交互的上下文 Prefill 上——本地 1,748 次 RDKit 诊断的等待时间完全不计费。*

## 进阶探索：`v2 → v3.1`（未见 Murcko 骨架大榜 & Test-Time Scaling）

在 `v1` 跑通最小闭环后，我们进一步将数据扩展至 **ZINC-250k 全分布 + Bemis-Murcko 零骨架泄漏划分（`3,264 train / 100 dev / 200 test`）**，系统性地解决了 **4B 长程 RL 策略崩塌（Reverse-KL + 轨迹长度归一化）** 与 **27B 强基座窄带优势衰减（GRPO Z-score + 严格达标锐化）**，并在推理期引入 **RDKit 精确验证器 Best-of-K**：

<div align="center">
  <img src="./docs/images/v2_v3/v2_v3_leaderboard.png" alt="MolOpt-Agent v2 到 v3.1 七方同口径盲测榜单" width="100%">
</div>

| <img src="./docs/images/v2_v3/v2_vs_v21_collapse_fix.png" alt="v2 崩塌诊断与 v2.1 KL 治本" width="100%"> | <img src="./docs/images/v2_v3/v3_scaling_and_difficulty.png" alt="v3.1 Test-Time Scaling 与按初始难度分桶" width="100%"> |
|:--:|:--:|
| **防崩塌治本**：`v2` 在 Step 40 后 SMILES 语法先验崩塌（`76.6% → 32.0%`）；`v2.1` 加 Reverse-KL 锁在 `≤ 0.022`，100 步全程稳守 `75%–87%` | **Test-Time Scaling**：零额外训练成本下，`27B v3.1` 从 `Bo1 → Bo4` 将未见骨架全达标率从 `32.3% → 53.0%`（正常先导区高达 **`75.0%`**） |

> 完整七方数据表、分项约束热力图、帕累托迁移图与典型进化案例详见 **[docs/experiments_v2_v3.md](docs/experiments_v2_v3.md)**（可用 `uv run python scripts/generate_v2_v3_figures.py` 一键重绘全部图表）。

## 真实 3D 蛋白对接：`v4 → v4.2`（Human EGFR `1M17` + AutoDock Vina 1.2.7 · 4B vs 27B Scaling Law）

将本地工具从 2D RDKit 升级至 **真实抗癌靶点 EGFR 酪氨酸激酶晶体结构（PDB: `1M17`）+ 本地 AutoDock Vina 1.2.7 3D 对接**：从 `v4` 起点分布诊断、`v4.1` 4B 突破（`40.9%`）、`v5` 显式 3D 残基反馈单变量消融（揭示 4B 上下文税与极性过修），最终在 `v4.2`（`Qwen3.8-27B`）刷出 **`58.0%`（`51/88`）7 项严格全达标、3D 对接达标 `72.7%`、全集均值 `-8.424 kcal/mol`、仅 `4.30` 次工具调用**，并产生 **2 例超越原研上市药 Erlotinib (`-9.64 kcal/mol`) 的未见骨架**（最强 **`-10.24 kcal/mol`, `LE=0.445`, `r=1.000`**）：

<div align="center">
  <img src="./docs/images/v4_2_scaling/v4_2_3d_scaling_law.png" alt="EGFR 1M17 真实 3D 蛋白对接 4B vs 27B 完整 Scaling Law" width="100%">
</div>

| <img src="./docs/images/v4_2_scaling/v4_2_rl_gain_and_efficiency.png" alt="27B 纯 RL 净增益与七方帕累托效率前沿" width="100%"> | <img src="./docs/images/v4_egfr/v4_1_docking_and_anti_hacking.png" alt="v4.1 3D 结合能迁移与反 MW Hacking 核查" width="100%"> |
|:--:|:--:|
| **27B 纯 RL 净增益 & 帕累托效率**：同口径 `Bo4` 下 40 步 RL 将 3D 对接达标推高 `+9.1 pp` (`63.6% → 72.7%`)、超强分子 `+71%`，同时工具调用 `-9%`（`4.30` 次，全场最快） | **反 MW Hacking 实证**：4B `v4.1` 平均增重仅 `+1.5 Da`、`LE=0.377`；27B `v4.2` 全员 `MW ≤ 429 Da`（`100% ≤ 500 Da`），增效全靠精准药效团 |

<div align="center">
  <img src="./docs/images/v4_2_scaling/v4_2_top_cases_27b.png" alt="v4.2 27B 精选 4 个真实药物化学 3D 对接突破案例" width="100%">
</div>

> 完整 `v4 → v4.2` 七方对照、4B/27B 案例与交互式 3D 复合物网页详见 **[docs/experiment_v4_egfr_docking.md](docs/experiment_v4_egfr_docking.md)**；`v5` 显式 3D 残基反馈控制变量消融与机制拆解详见 **[docs/experiment_v5_pocket_ablation.md](docs/experiment_v5_pocket_ablation.md)**。

## 它是怎么工作的

<div align="center">
  <img src="./docs/images/pipeline_anatomy.png" alt="MolOpt-Agent 端到端数据流" width="100%">
</div>

*端到端管线：Seed SMILES 编码 → 远端采样出结构化工具调用 → 本地 RDKit 5ms 内返回 JSON observation 并拼回真实 token 前缀 → 本地可验证打分 → 整条多轮轨迹压成 1 个右移对齐的 `trio.Datum` 提交 PPO。*

| <img src="./docs/images/chemist_closed_loop.png" alt="药物化学家闭环 vs 单轮盲猜" width="100%"> | <img src="./docs/images/pareto_before_after.png" alt="QED-SA 成药甜点区迁移" width="100%"> |
|:--:|:--:|
| **为什么适合 Agentic RL**：化学家真实的「提出假设 → 计算验证 → 针对性改官能团」闭环，天然就是多轮工具调用任务 | **训练带来了什么**：`Step 10 → Step 20`，分子几乎全部朝左上角的绿色成药甜点区（高 QED、低 SA）迁移 |

## 核心亮点

- **算力与科学仿真解耦**：本地 CPU 即可运行 RDKit 工具闭环（`< 5ms/次`），远程由 PyTRIO 完成多轮采样与 RL 梯度更新。
- **严谨的多轮 Agentic RL 工程实现**：
  - Turn 0 共享 Prompt × G 采样 + 分叉后异步并发多轮交互；
  - 严格 Token 前缀连续性（不重编码历史 assistant token，确保 `old_logprobs` 1-to-1 对齐）；
  - Observation Mask（RDKit 工具返回值进入上下文但不参与 loss）；
  - 完整同题 Group 内计算相对 Advantage + Padded Token 面积 Micro-Batch 累积 + `n_k / N` 缩放 + PyTRIO 内置 PPO Clip-Higher (`0.8 / 1.28`)。
- **防 Reward Hacking 的多目标可验证奖励**：结合合法性惩罚、未修改惩罚、Tanimoto 相似度平方门控、QED/LogP/SA 连续 Shaping 与 PAINS/Brenk 结构警示过滤。
- **科研级可视化出片套件**：
  - MCS 对齐 + 改动官能团高亮的 **2D 分子进化条**（支持训练时实时上传 SwanLab）；
  - **QED vs SA Score 成药甜点区迁移图**；
  - RDKit ETKDGv3 + MMFF94 + 3Dmol.js **交互式 3D 构象对比网页**。

## 快速开始

### 1. 安装依赖

```bash
uv sync --extra dev
```

### 2. 本地验证（零 API Key 即可运行）

```bash
# 运行全部单元测试（化学引擎、防作弊奖励、多轮前缀连续性与 Datum Mask）
uv run pytest -v

# 一键生成 2D 分子进化图、QED-SA 帕累托图与 3D 交互对比网页
uv run python demo_visualize.py
```

生成的离线可视化位于 `outputs/demo/`：
- `outputs/demo/evolution_strip.png`
- `outputs/demo/qed_sa_pareto.png`
- `outputs/demo/comparison_3d.html`

### 3. 选择实验配置（`v1` ~ `v5` 隔离并存）

仓库通过 `configs/*.yaml` 管理不同阶段的实验，数据目录、权重产物与评测目录完全隔离，互不覆盖；任意单项参数仍可通过命令行直接覆盖：

| 配置 | 基座 | 数据规模与划分 | 核心策略 & 步数 | 工具预算 | 盲测核心结果 |
|---|---|---|---|---|---|
| [`configs/v1.yaml`](configs/v1.yaml) | `Qwen3.5-4B` | ZINC-250k 随机 `200 / 30 / 40` | `20` 步 PPO · 恒定 LR `3e-5` | `4` | `15.0%` (40 题教程基线) |
| [`configs/v2.yaml`](configs/v2.yaml) | `Qwen3.5-4B` | ZINC-250k 全分布 + **Murcko 零泄漏** `3264 / 100 / 200` | `100` 步 PPO · Cosine LR `3e-5`（Step 40 峰值） | `6` | `22.5%` / Reward `+0.528` |
| [`configs/v2_1.yaml`](configs/v2_1.yaml) | `Qwen3.5-4B` | 复用 `data/v2/`（`filter_cyclic_only` 2,322 含环） | `100` 步 **Reverse-KL `0.02` + 长度归一化** · LR `1.5e-5` | `6` | `17.5%` / Reward **`+0.587`** |
| [`configs/v3.yaml`](configs/v3.yaml) | `Qwen3.8-27B` | 复用 `data/v2/`（2,322 含环） | `50` 步稳态 RL · KL `0.01` · LR `1.0e-5` | `6` | `32.0%` / Reward `+0.748` |
| [`configs/v3_1.yaml`](configs/v3_1.yaml) | `Qwen3.8-27B` | 复用 `data/v2/`（2,322 含环） | `40` 步 **GRPO Std 归一化 + 达标锐化** · KL `0.003` | `6` | Bo1 `30.5%` (`+0.793`) · **Bo4 `53.0%` (`+0.884`)** |
| [`configs/v4_egfr_4b.yaml`](configs/v4_egfr_4b.yaml) | `Qwen3.5-4B` | **EGFR `1M17` 真实 3D 对接** + Murcko 零泄漏 (`150/35/46`) | `60` 步 AutoDock Vina 3D 对接 · KL `0.015` | `6` | 同 `n=88` 测试集：`+0.513` · 7 项 `22.7%`（原 `n=46` 为 `+0.310`） |
| [`configs/v4_1_egfr_4b.yaml`](configs/v4_1_egfr_4b.yaml) | `Qwen3.5-4B` | **EGFR `1M17` 干净先导库** (`SA≤3.6, LogP≥1.0`, `286/66/88`) | `60` 步 **AutoDock Vina 3D 对接 + 放轻 KL `0.005`** + Bo4 | `6` | Bo1 `+0.638` (`18.2%`) · **Bo4 `+0.810` (`40.9%` / 胜率 `92.0%`)** |
| [`configs/v4_2_egfr_27b.yaml`](configs/v4_2_egfr_27b.yaml) | `Qwen3.8-27B` | 复用 `data/v4_1_egfr/`（**4B vs 27B 3D Scaling**） | `40` 步 **27B GRPO (`kl=0.003`, `T=0.85`)** + Bo4 | `6` | **Bo4 `58.0%` (`+0.856`, `-8.424 kcal/mol`, `4.30` tools, 两例超 Erlotinib)** |
| [`configs/v5_egfr_pocket_4b.yaml`](configs/v5_egfr_pocket_4b.yaml) | `Qwen3.5-4B` | 复用 `data/v4_1_egfr/`（严格单变量消融） | `60` 步 **+ 显式 3D 残基交互反馈** (`pocket_feedback=true`) | `6` | Bo1 `+0.576` (`17.0%`) · Bo4 `+0.759` (`31.8%`, 氢键 **`+16.5%`**, `LE 0.384`) |

### 4. 准备数据集

```bash
# 复现教程 v1（train=200 / dev=30 / test=40 -> data/v1/）
uv run python prepare_data.py --config configs/v1.yaml

# 构建 v2/v2.1/v3/v3.1 共用的大规模零骨架泄漏数据集（-> data/v2/）
uv run python prepare_data.py --config configs/v2.yaml

# 可选：覆盖规模或更换数据源（如扩到 5,000 条、使用 GuacaMol / 靶点 CSV / 离线精选库）
uv run python prepare_data.py --config configs/v2.yaml --train-size 5000
uv run python prepare_data.py --config configs/v2.yaml --source guacamol
uv run python prepare_data.py --config configs/v2.yaml --smiles-file path/to/target_leads.csv
uv run python prepare_data.py --config configs/v1.yaml --source curated
```

### 5. 启动 PyTRIO Agentic RL 训练

```bash
# 首次使用前完成认证
uv run trio login
uv run swanlab login   # 或在训练命令中传入 --swanlab-mode offline / --no-swanlab

# 5 步快速冒烟测试（基于 v1 配置临时覆盖步数）
uv run python train.py --config configs/v1.yaml --steps 5 --batch-size 2 --group-size 4 --vis-every 2

# 复现任意版本（产物严格隔离至 outputs/v1、outputs/v2_1、outputs/v3、outputs/v3_1）
uv run python train.py --config configs/v1.yaml
uv run python train.py --config configs/v2_1.yaml
uv run python train.py --config configs/v3_1.yaml
```

### 6. Base vs RL 统一评测与 Test-Time Scaling（`--best-of-k`）

```bash
# 单次采样评测（Best-of-1）
uv run python eval.py --config configs/v3_1.yaml --model-path "<V3_1_WEIGHTS_PATH>" --run-name v3_1

# 推理期 Test-Time Scaling（Best-of-4 + RDKit 精确验证选优，自动输出 Best-of-1..4 曲线）
uv run python eval.py --config configs/v3_1.yaml --model-path "<V3_1_WEIGHTS_PATH>" \
  --best-of-k 4 --temperature 0.7 --run-name v3_1-bo4 \
  --compare-summaries outputs/eval_v2/v2-base-tool-use/summary.json \
    outputs/eval_v2/v2-qwen38-27b-base-tool-use/summary.json \
    outputs/eval_v3/v3_1/summary.json
```

## 完整教程与进阶报告

- **入门实战教程（v1）**：[docs/tutorial.md](docs/tutorial.md)（《MolOpt-RL：一杯瑞幸，用 Agentic RL 训练一个药物分子优化 Agent》）——涵盖训推 Pipeline、分子生命周期拆解、MCS 对齐 2D/3D 可视化、防作弊奖励设计、20 步 PPO 与真实账单拆解。
- **进阶实验报告（v2 → v3.1）**：[docs/experiments_v2_v3.md](docs/experiments_v2_v3.md)——涵盖 ZINC-250k 全分布与 Murcko 零骨架泄漏划分、Step 40 策略崩塌诊断与 Reverse-KL 治本、27B GRPO 窄带优势修复与 Best-of-4 Test-Time Scaling（未见骨架 `53.0%` / 正常先导区 `75.0%`）。
- **Route B1 3D 蛋白对接实验报告（v4 → v4.2）**：[docs/experiment_v4_egfr_docking.md](docs/experiment_v4_egfr_docking.md)——接入真实 **EGFR 激酶晶体结构（PDB: `1M17`）+ AutoDock Vina 1.2.7**，完整呈现 `v4` 分布诊断 → `v4.1` 4B 突破（`40.9%`）→ `v4.2` 27B 登顶（**`58.0%`** 7 项全达标、均值 `-8.424 kcal/mol`、两例超越 Erlotinib `-10.24`、纯 RL 净增 `+5.7 pp` 与 3D 交互复合物网页）。
- **3D 残基交互反馈控制消融报告（v5 vs v4.1）**：[docs/experiment_v5_pocket_ablation.md](docs/experiment_v5_pocket_ablation.md)——同数据、同超参、同奖励严格单变量消融，揭示 4B 小模型上的 **2D→3D 接地鸿沟、极性过修（氢键 `+16.5%` / `ΔMW -7.7 Da`）与 `+21%` 上下文税**（以及与 `v4.1` 联合覆盖 `47.7%` 的策略互补性）。
- **历轮实验计划与改动档案（v1 → v5）**：[docs/plan/README.md](docs/plan/README.md)——按实验轮次一文一档，完整记录每轮的立项动机、代码/数据/超参 diff、复现命令、实测结论与驱动下一轮的问题诊断。

<div align="center">
  <img src="./docs/images/thanks_illustration.png" alt="谢谢你看到这里" width="60%">
</div>
