# MolOpt-Agent: 基于 PyTRIO 的药物分子多轮优化 Agentic RL

<div align="center">
  <img src="./docs/images/head.png" alt="MolOpt-Agent" width="100%">
</div>

一个完整可运行、零本地 GPU 依赖的 **AI for Science × Agentic RL** 实战项目与教程。
通过 **PyTRIO**（云端 LoRA 采样与 PPO/GRPO 更新）+ **RDKit**（本地毫秒级药物化学工具引擎）+ **SwanLab**（指标与分子进化图实时追踪），训练 `Qwen/Qwen3.5-4B` 像药物化学家一样多轮诊断并优化先导化合物。

> **20 步 PPO 实测结果（40 个未见 ZINC-250k 测试分子 · PyTRIO 总花销 ¥13.52）**：
> `Valid Modified SMILES`: `5.0% → 90.0%`（合法分子率 `97.5%`） · `5 项全达标`: `2.5% → 15.0% (6×)` · `平均 Reward`: `-0.429 → +0.589` · `截断率`: `85.0% → 0.0%` · [SwanLab 完整曲线](https://swanlab.cn/@ZeyiLin/pytrio-molopt-agent/runs/7sdd2nl8) · [完整图文教程](docs/tutorial.md)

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
