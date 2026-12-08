# MolOpt-Agent 进阶实验报告：`v2 → v2.1 → v3 → v3.1 @ Best-of-4`

> 本文记录在 [`v1` 最小闭环教程](./tutorial.md)（200 条训练集 · 20 步 PPO · `Qwen3.5-4B`）之后的四轮系统性实验迭代：从 **ZINC-250k 全分布与 Bemis-Murcko 零骨架泄漏划分**、**长程 RL 策略崩塌诊断与 Reverse-KL 治本**，到 **切换 `Qwen/Qwen3.8-27B` 解决窄带优势衰减**，再到 **RDKit 精确验证器驱动的 Test-Time Scaling（Best-of-4）**。
>
> **最终战绩（200 题严格未见 Bemis-Murcko 骨架盲测 · 158 个全新骨架 · 0 骨架泄漏）**：
> `4B Base (6.0%) → 4B v2 (22.5%) → 27B Base (30.0%) → 27B v3 (32.0%) → 27B v3.1 (Reward +0.793 / 100% 合法) → 27B v3.1 @ Best-of-4`：**5 项全达标 `53.0%`（106/200） · 正常先导区 `[0.55, 0.63)` 高达 `75.0%` · 平均 Reward `+0.884` · 平均 QED `0.811` · 截断率 `0.0%`**。

---

## 1. 总览：七方同口径盲测榜单

所有 7 组实验均在**完全相同的 200 题严格未见 Bemis-Murcko 骨架测试集**（`data/v2/test.jsonl`，`max_tool_calls = 6`，`max_trajectory_tokens = 8192`）与**同一套防 Reward Hacking 评估函数**下评测：

<div align="center">
  <img src="./images/v2_v3/v2_v3_leaderboard.png" alt="MolOpt-Agent v2 到 v3.1 七方同口径盲测榜单" width="100%">
</div>

| 模型 / 策略 | 配置 | **`Reward`** | **`5 项全达标`** | `valid_mod` | `trunc` | `QED` (`≥0.80`) | `Sim ≥ 0.40` | `LogP` | `SA ≤ 3.5` | `Alerts=0` (清除率) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4B Base (+RDKit)` | `v2.yaml` | `-0.380` | `6.0%` (12) | `8.5%` | `74.0%` | `0.798*` (`6.0%`) | `8.5%` | `7.5%` | `8.5%` | `8.5%` (`7.0%`) |
| `4B v2 (Step 40)` | `v2.yaml` | `+0.528` | `22.5%` (45) | `88.5%` | `0.5%` | `0.767` (`44.0%`) | `53.5%` | `71.0%` | `82.5%` | `82.5%` (`76.0%`) |
| `4B v2.1 (Step 100)` | `v2_1.yaml` | `+0.587` | `17.5%` (35) | `89.0%` | `6.0%` | `0.724` (`33.0%`) | `68.0%` | `65.0%` | `84.5%` | `79.5%` (`76.0%`) |
| `27B Base (零RL)` | `v3.yaml` | `+0.738` | `30.0%` (60) | `97.5%` | `0.5%` | `0.765` (`47.5%`) | `77.0%` | `82.5%` | `90.5%` | `87.0%` (`83.7%`) |
| `27B v3 (50步 RL)` | `v3.yaml` | `+0.748` | `32.0%` (64) | `98.0%` | `0.0%` | `0.775` (`52.0%`) | `75.5%` | `79.0%` | `91.5%` | `89.0%` (`83.7%`) |
| `27B v3.1 (Bo1)` | `v3_1.yaml` | `+0.793` | `30.5%` (61) | **`100.0%`** | **`0.0%`** | `0.773` (`47.5%`) | `81.5%` | `84.0%` | `92.5%` | `92.0%` (`88.4%`) |
| **`27B v3.1 @ Bo4 ★`** | `v3_1.yaml` | **`+0.884`** | **`53.0%` (106)** | **`100.0%`** | **`0.0%`** | **`0.811` (`65.5%`)** | **`90.0%`** | **`89.5%`** | **`93.5%`** | **`93.5%` (`89.9%`)** |

> 注：`4B Base` 的 `mean_qed = 0.798*` 仅是其未截断的 17 个幸存样本（`8.5%`）的条件均值；其余 `91.5%` 均未能输出合法分子。

<div align="center">
  <img src="./images/v2_v3/v2_v3_constraint_heatmap.png" alt="七组模型分项约束达标矩阵" width="100%">
</div>

---

## 2. 基准升级：ZINC-250k 全分布 + Bemis-Murcko 零骨架泄漏

相比 `v1`（随机扫描 15,000 行、随机切分 `200 / 30 / 40`），`v2` 对 [prepare_data.py](../prepare_data.py) 做了四项科研级升级：
- **全分布扫描与加速**：`--max-scan 0` 扫描全部 ZINC-250k，采用两阶段 RDKit 筛选（先语法/重原子/QED，再 SA/PAINS/Murcko）+ 多进程并行；同时支持 `--source guacamol` 与本地 `.smi/.csv/.tsv` 靶点库。
- **QED 分层抽样 + 单骨架上限**：按 `seed_qed ∈ [0.25, 0.62]` 均分为 5 桶、单骨架最多保留 5 个分子，确保覆盖从极难（`QED ≈ 0.26`）到常规先导的完整化学分布。
- **严格 Bemis-Murcko 骨架划分**：按规范 Murcko 骨架整组分配 `train / dev / test`，硬断言 `train ∩ dev = train ∩ test = dev ∩ test = ∅`（详见 `data/v2/dataset_stats.json`）：
  - `train`: `3,264` 条（其中 `2,322` 条含环骨架 + `942` 条无环分子，`1,868` 个唯一骨架，平均 QED `0.439`）
  - `dev`: `100` 条（`82` 个全新未见环骨架，平均 QED `0.434`）
  - `test`: `200` 条（`158` 个全新未见环骨架，平均 QED `0.450`，带毒警示率 `64.5%`）
- **配置隔离架构**：新增 [molopt/config.py](../molopt/config.py) 与 `configs/v1.yaml` ~ `configs/v3_1.yaml`，各版本数据、权重、日志与评测目录完全隔离、互不覆盖，且命令行可覆盖任意单项参数。

---

## 3. 实验演进复盘：每一次迭代发现了什么、解决了什么？

### 阶段 A（`v2 → v2.1`）：4B 长程 RL 的策略崩塌诊断与治本

- **`v2`（4B · 无 KL · LR `3e-5` · `max_tool_calls = 6`）**：
  - Step 0 → 39 爬坡非常猛，在 200 题未见骨架盲测上，**`v2-step40`** 将 `4B Base` 的全达标率从 `6.0% → 22.5%`（`3.75×`）、合法修改率从 `8.5% → 88.5%`、截断率从 `74.0% → 0.5%`，逐题配对胜率高达 **`85.5%` vs `3.5%`**。
  - 但在 **Step 40 → 56** 出现明显策略崩塌：`format` 仍保持 `92%–100%`，但调工具写出的 **`tool/valid_smiles_rate` 从 `76.6%` 断崖跌至 `32.0%`**，Reward 跌回 `+0.034 ~ +0.185`。
  - **根因**：6 轮长轨迹让每步有效梯度 token 涨到 `~50k`（`v1` 的 `2.5×`），无 KL 锚定 + 较高学习率 + 长失败轨迹梯度权重过大，冲毁了 4B 基座的 SMILES 化学语法先验。

<div align="center">
  <img src="./images/v2_v3/v2_vs_v21_collapse_fix.png" alt="v2 策略崩塌诊断与 v2.1 Reverse-KL 治本" width="100%">
</div>

- **`v2.1`（4B · Reverse-KL `0.02` + 轨迹长度归一化 + 含环训练集对齐 · 100 步）**：
  - 在 [train.py](../train.py) 与 [molopt/training_utils.py](../molopt/training_utils.py) 引入冻结基座 `compute_logprobs_async` 逐 token Reverse-KL 惩罚、按 $\bar{L}/L_i$ 轨迹长度归一化、以及 `filter_cyclic_only: true`（剔除训练集 942 条无环分子，与 100% 含环测试集分布对齐）。
  - **结果**：**稳跑满 100 步零崩塌**，`tool/valid_smiles_rate` 全程稳守 `75%–87%`，Reverse-KL 锁在 `≤ 0.022`；200 题平均 Reward 刷新 4B 新高 **`+0.587`**（逐题胜率 `46.5%` 击败 `v2-step40`），`Sim ≥ 0.40` 从 `53.5%` 大涨至 **`68.0%`**。
  - **揭示 4B 帕累托边界**：由于 KL 锚定的是弱 4B 基座，模型变得偏保守，`QED ≥ 0.80` 停在 `33.0%`，全达标率 `17.5%` 略低于激进的 `v2-step40`（`22.5%`）。

---

### 阶段 B（`27B Base → v3 → v3.1`）：强基座窄带优势衰减的发现与修复

- **`Qwen/Qwen3.8-27B Base`（零 RL）**：凭借更强的有机化学先验与骨架控制力，零训练即达到 **`30.0%` 全达标、`97.5%` 合法、`77.0%` `Sim ≥ 0.40`、`+0.738` Reward**。
- **`v3`（27B · 50 步 RL · 无 Std 归一化 · `kl_coef=0.01`, `lr=1e-5`）**：
  - 全程 0 截断，将全达标率推至 `32.0%`、`QED ≥ 0.80` 首次过半（`52.0%`）、Reward `+0.748`。
  - **核心诊断**：27B 的奖励高度集中在 **`[0.67, 1.00]` 窄区间**（25% 分位即 `0.666`，中位数 `0.800`）；沿用未归一化的 `r - mean` 导致组内优势只有 `±0.05 ~ ±0.12`（比 4B 小 5 倍），50 步总 KL 仅 `0.018`，策略几乎没挪动。
- **`v3.1`（27B · 40 步 GRPO · 组内 Z-score 归一化 + 严格达标锐化奖励 + 轻量 KL `0.003`）**：
  - 开启 `normalize_adv_std: true` + `adv_std_floor: 0.05`（防止极小噪声组除爆）+ 训练期 `strict_success_bonus: 0.5`（评测与日志口径不变），把有效 `adv_abs` 恢复至 `0.63–0.91`，`kl` 健康升至 `0.052`。
  - **结果**：在 200 题未见骨架上实现 **`100.0%`（200/200）合法有效修改、`0.0%` 截断**，平均 Reward 跃升至 **`+0.793`**（逐题击败 `27B Base` **45.5% vs 30.5%**），四项单约束创全系列新高：`Sim ≥ 0.40` **`81.5%`**、`LogP` **`84.0%`**、`SA ≤ 3.5` **`92.5%`**、`Alerts = 0` **`92.0%`**（带毒清除率 **`88.4%`**）。

---

### 阶段 C（`v3.1 @ Best-of-4`）：RDKit 精确验证器驱动的 Test-Time Scaling

在 `v3.1 (Bo1)` 没全绿的 139 题中，有 **62 题 4 项全绿唯独差 QED**（其中 26 题 QED 已在 `0.75–0.799`）。因为科学计算拥有**本地毫秒级零误差验证器（RDKit）**，我们在 [eval.py](../eval.py) 中新增 `--best-of-k`（Turn-0 共享 Prompt KV-cache 并发采样 `K` 条独立轨迹，RDKit 验证器精确选优并计算无偏 `Best-of-1..K` 缩放曲线）：

<div align="center">
  <img src="./images/v2_v3/v3_scaling_and_difficulty.png" alt="v3.1 Test-Time Scaling 曲线与按初始难度分桶表现" width="100%">
</div>

- **零额外训练成本，单靠推理期 `Best-of-1 → Best-of-4`（`temp=0.7`）**：
  - 5 项全达标率从 **`32.25% → 43.25% → 49.25% → 53.00%`（106/200，+20.75 pp）**；
  - 期望最优 Reward 从 **`+0.759 → +0.839 → +0.869 → +0.884`**；
  - 全集平均 QED 突破 **`0.811`**（`ΔQED = +0.361`，**`99.0%` 分子显著提 QED**），五项单约束全部达到 **`65.5%–93.5%`**！
- **按初始难度分桶**：在常规先导区 `seed_qed ∈ [0.55, 0.63)`，5 项全达标率高达 **`75.0%`**（平均 Reward **`+0.953`**、平均 QED **`0.855`**、平均 Sim **`0.51`**）；即便在极其苛刻的 `[0.25, 0.35)` 极难区，也把全达标率拉到了 `27.8%`（平均 QED `0.757`）。

---

## 4. 视觉实证：200 题成药甜点区迁移 & 未见骨架 2D 进化案例

<div align="center">
  <img src="./images/v2_v3/v31_bo4_pareto.png" alt="27B v3.1 @ Bo4 200 题未见骨架 QED-SA 帕累托迁移" width="100%">
</div>

*200 个未见 Murcko 骨架种子（蓝圆点）几乎全部向左上角绿色成药甜点区（`QED ≥ 0.80, SA ≤ 3.5`）强势跃迁，其中 106 个绿色菱形满足全部 5 项严苛约束。*

<div align="center">
  <img src="./images/v2_v3/v31_bo4_top_evolution.png" alt="未见骨架 zinc250k_03471 两轮从 QED 0.307 跃升至 0.906" width="100%">
</div>

*典型案例 `zinc250k_03471`（初始 `QED = 0.307`、`LogP = 4.72`、含 2 项 `phthalimide` 结构警示）：第 1 轮果断脱除多余芳环/吡啶鎓将 `QED` 推至 `0.864`、`LogP` 降至 `2.57`；第 2 轮根据 RDKit 返回的剩余 1 项 `phthalimide` 警示精准开环改为乙酰氨基甲酰基，一举实现 **`QED 0.307 → 0.906 (+0.598)`、`LogP 2.46`、`SA 2.53`、`Sim 0.444`、`Alerts 0 (Clean)`、`Reward = 1.000`**。交互式 3D 构象对比见 [v31_bo4_best_3d_comparison.html](./images/v2_v3/v31_bo4_best_3d_comparison.html)。*

---

## 5. 一键复现命令

```bash
# 1. 准备 v2 大规模零骨架泄漏数据集（data/v2/，v2 / v2.1 / v3 / v3.1 共用）
uv run python prepare_data.py --config configs/v2.yaml

# 2. 训练对应版本（任选其一，产物完全隔离）
uv run python train.py --config configs/v2.yaml     # 4B 无 KL 对照
uv run python train.py --config configs/v2_1.yaml   # 4B Reverse-KL 稳态 100 步
uv run python train.py --config configs/v3.yaml     # 27B 稳态 50 步
uv run python train.py --config configs/v3_1.yaml   # 27B GRPO 锐化信号 40 步（推荐）

# 3. 评测 Best-of-1 与 Best-of-4（Test-Time Scaling）
uv run python eval.py --config configs/v3_1.yaml --model-path "<V3_1_PATH>" --run-name v3_1
uv run python eval.py --config configs/v3_1.yaml --model-path "<V3_1_PATH>" \
  --best-of-k 4 --temperature 0.7 --run-name v3_1-bo4

# 4. 一键重绘本报告全部图表到 docs/images/v2_v3/
uv run python scripts/generate_v2_v3_figures.py
```
