# MolOpt-Agent: 基于 PyTRIO 的药物分子多轮优化 Agentic RL

<div align="center">
  <img src="./docs/images/head.png" alt="MolOpt-Agent：零本地 GPU，用 PyTRIO 训练一个会调 RDKit 的药物分子优化 Agent" width="100%">
</div>

一个完整可运行、零本地 GPU 依赖的 **AI for Science × Agentic RL** 实战项目与教程。
通过 **PyTRIO**（云端 LoRA 采样与 PPO/GRPO 更新）+ **RDKit**（本地毫秒级药物化学工具引擎）+ **SwanLab**（指标与分子进化图实时追踪），训练 `Qwen/Qwen3.5-4B` 像药物化学家一样多轮诊断并优化先导化合物。

> **20 步 PPO 实测结果（40 个未见 ZINC-250k 测试分子 · PyTRIO 总花销 ¥13.52）**：
> `Valid Modified SMILES`: `5.0% → 90.0%`（合法分子率 `97.5%`） · `5 项全达标`: `2.5% → 15.0% (6×)` · `平均 Reward`: `-0.429 → +0.589` · `截断率`: `85.0% → 0.0%` · [SwanLab 完整曲线](https://swanlab.cn/@ZeyiLin/pytrio-molopt-agent/runs/7sdd2nl8) · [完整图文教程](docs/tutorial.md)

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

### 3. 准备数据集

```bash
# 优先从 HuggingFace 下载 ZINC-250k 筛选先导化合物，离线自动回退到内置精选化合物库
uv run python prepare_data.py --source auto --train-size 200 --dev-size 30 --test-size 40

# 或显式使用内置离线精选库
uv run python prepare_data.py --source curated
```

### 4. 启动 PyTRIO Agentic RL 训练

```bash
# 首次使用前完成认证
uv run trio login
uv run swanlab login   # 或在训练命令中传入 --swanlab-mode offline / --no-swanlab

# 5 步快速冒烟测试
uv run python train.py --steps 5 --batch-size 2 --group-size 4 --max-tool-calls 3 --vis-every 2

# 完整训练示例
uv run python train.py \
  --base-model Qwen/Qwen3.5-4B \
  --steps 40 --batch-size 4 --group-size 6 \
  --max-tool-calls 4 --loss-fn ppo --clip-low 0.8 --clip-high 1.28
```

### 5. Base vs RL 统一评测

```bash
uv run python eval.py --mode text-only --run-name base-text-only
uv run python eval.py --mode tool-use --run-name base-tool-use
uv run python eval.py --mode tool-use --model-path "<SAVED_WEIGHTS_PATH>" --run-name molopt-rl \
  --compare-summaries outputs/eval/base-text-only/summary.json outputs/eval/base-tool-use/summary.json
```

## 完整实战教程

详见 [docs/tutorial.md](docs/tutorial.md)（《MolOpt-RL：一杯瑞幸，用 Agentic RL 训练一个药物分子优化 Agent》）：从「药物分子优化为什么天生适合 Agentic RL」讲起，涵盖训推 Pipeline 与分子生命周期 5 步拆解、同一批未见测试分子的 Before/After 实测对照、MCS 对齐 2D 进化条与 3D 构象可视化、ZINC-250k 数据筛选、阻断 Reward Hacking 的四道防线、20 步 PPO 配置与 PyTRIO 真实账单拆解，以及可一键复现的训练命令与后续探索方向。

<div align="center">
  <img src="./docs/images/thanks_illustration.png" alt="谢谢你看到这里" width="60%">
</div>
