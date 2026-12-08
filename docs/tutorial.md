# MolOpt-RL：一杯瑞幸，用 Agentic RL 训练一个药物分子优化 Agent

![MolOpt-RL：一杯瑞幸，用 Agentic RL 训练药物分子优化 Agent](./images/cover_molopt_rl.png)


> **代码与复现资源**
> 
> - 完整代码：https://github.com/Zeyi-Lin/Agentic-RL-RDKit-PyTRIO
> - 训练与测试数据：[`edmanft/zinc250k`](https://huggingface.co/datasets/edmanft/zinc250k)（筛选切分 `train=200 / dev=30 / test=40`，附离线精选库兜底）
> - SwanLab：[查看本次 20 步正式训练的完整曲线与分子进化图](https://swanlab.cn/@ZeyiLin/pytrio-molopt-agent/runs/7sdd2nl8)
> - PyTRIO：[官网](https://pytrio.com) / [官方文档](https://docs.pytrio.com/docs)


药物分子优化是AI4S领域的经典问题。

比如，在新药研发的**先导化合物优化（Lead Optimization）**阶段，药物化学家拿到的初始候选分子往往“浑身是毛病”：类药性偏低、脂溶性过高、合成难度大等等。这时，需要经过一系列的实验流程，来不断优化、改进这些分子。

于是我想，这个流程能不能用AI来做呢？

![MolOpt-Agent：用 PyTRIO 训练药物分子多轮优化 Agent](./images/molopt_agent_banner.png)

比如，我们可以通过 LLM + RDKit 这样的工具 组成一个Agent，让AI像人一样自动、多轮迭代式地完成药物分子优化，想来应该是没问题的。

不过，在实际上使用过程中，由于LLM对于垂类Science场景并没有经过足够的优化，往往表现不尽如人意。

但是好在，我们可以通过后训练来优化LLM在垂类Agent场景的表现，比如最近十分流行的Agentic RL（智能体强化学习），就是为这个场景而生。

说干就干！本次教程我们以 药物分子优化 为主题，通过Agentic RL来优化 **Qwen3.5-4B**，来验证方法的可行性。

另外，由于Agentic RL在传统GPU上训练存在上手门槛高、算力需求大的问题，并不友好。所以本次实验通过调用 PyTRIO 的Training API的方式完成。PyTRIO 是一个专为LLM后训练（监督学习、强化学习）设计的训练API，在一台普通笔记本电脑上就可以轻松完成原本复杂Agentic RL的训练。

![PyTRIO 品牌标识](./images/pytrio_logo.png)

先来看看实验结果：一共跑了 **20 Step，就在 40 个完全未见的 ZINC-250k 盲测先导化合物上：**

1. 有效修改分子产出率从 **`5.0%` 飙升至 `90.0%`**（合法 SMILES 率 `97.5%`）
2. 5 项严苛药物化学约束同时达标率提升 **6 倍（`2.5% → 15.0%`）**
3. 含毒警示基团的清除率达到 **`55.6%`**
4. 多轮截断死循环率从 **`85.0%` 直接压到 `0.0%`**。

![MolOptBench 40 题四维性能榜单](./images/benchmark_leaderboard.png)

成本也非常便宜，训练只花费 11.78元、评估 ¥1.74元，总计 ¥13.52。

很开心，不到一杯瑞幸生椰拿铁钱，我们就得到了一个能调用 RDKit 完成药物分子优化的Agent模型。


## 背景：药物分子优化，为什么天生适合 Agentic RL？

在**先导化合物优化**阶段，药物化学家拿到的初始候选分子（Seed SMILES）往往“处处漏水”：类药性（QED）偏低、脂溶性（LogP）过高导致难以口服吸收、合成难度（SA Score）偏大，甚至带着 PAINS/Brenk 毒性警示基团（如硝基、硫脲、酰肼、Michael 受体）。

化学家在优化候选分子时，流程是一个高度结构化的“提出假设 → 计算/实验验证 → 针对性改官能团”的闭环：

1. 看一眼当前分子哪几项指标不达标；
2. 保留核心药效骨架，针对性地替换一个有毒基团或剪短一条亲脂长链；
3. 用化学计算工具检验：SMILES 化合价合法吗？QED 升了吗？LogP 降到 `[1.0, 3.5]` 了吗？和原始骨架的 Tanimoto 相似度还保持在 `>= 0.40` 吗？
4. 根据工具报错或性质反馈，继续下一轮精细修饰，直到全部达标。

![单轮盲猜 vs 药物化学家 Agentic RL 结构化闭环](./images/chemist_closed_loop.png)

了解流程后，一个很自然的想法是构建Agent来实现这个流程。

但当我们把这件事直接丢给通用 4B 小模型时，会出现两种典型的翻车现场：

- **场景一：不给工具，让模型纯输出**：模型纯靠记忆瞎改 SMILES，要么括号/环编号写错直接非法，要么盲改一轮离目标还差十万八千里；
- **场景二：给模型工具，但没做后训练**：模型确实会调工具（ `RDKit`），但它不知道什么时候该止损、怎么按梯度逼近多目标——实测 **85% 的测试分子都会陷入反复试探直到耗尽预算被截断**，连最终答案都交不出来。

**这时候，就非常适合使用Agentic RL，来优化模型使用工具来给出正确答案的表现。**

在过去，Agentic RL的门槛很高，既不利于算法验证也不利于教学。但 **PyTRIO + 本地科学计算引擎（`RDKit`）**的组合， 恰好把 AI for Science 的强化学习门槛打到了地板：

- **算力与仿真解耦**：本地不需要任何显卡，普通 CPU 跑 `RDKit` 单次只要 **< 5ms**；大模型的并发多轮采样、PPO 反向传播和 LoRA 权重存储全部交给 PyTRIO 远端完成。
- **天然可验证的稠密奖励（RLVR）**：没有容易被钻空子的主观打分模型，化学合法性、QED、LogP、SA、Tanimoto 相似度与 PAINS/Brenk 警示全部由确定性化学定律严格计算。

所以我们这次选择用PyTRIO来完成这次教程实验。


## 先看实验结果

我们在完全相同的 40 个未见 ZINC-250k 测试分子、相同采样参数与相同工具预算（最多 4 次 `RDKit` 调用）下，对比了 4 个模型/权重：

| 模型 / 检查点 | 5 项全达标 (`strict_pass`) | 有效修改分子 (`valid_mod`) | 显著提 QED (`ΔQED≥0.15 & Sim≥0.4`) | 警示基团清除 (`Alerts→0`, n=27) | 超时截断率 (`truncated`) | 平均满足约束 (满分 5) | 平均 Reward |
|-|-|-|-|-|-|-|-|
| `Qwen3.5-4B`（Text-Only） | 0.0% (0/40) | 5.0% (2/40) | 0.0% (0/40) | 0.0% (0/27) | 0.0% | 0.12 / 5 | -0.449 |
| `Qwen3.5-4B`（Base + RDKit） | 2.5% (1/40) | 5.0% (2/40) | 5.0% (2/40) | 7.4% (2/27) | **85.0%** | 0.23 / 5 | -0.429 |
| **MolOpt-RL（Step 10, PPO）** | 5.0% (2/40) | 52.5% (21/40) | 27.5% (11/40) | 44.4% (12/27) | 37.5% | 1.82 / 5 | +0.145 |
| **MolOpt-RL（Step 20, PPO）** | **15.0% (6/40)** | **90.0% (36/40)** | **47.5% (19/40)** | **55.6% (15/27)** | **0.0%** | **3.05 / 5** | **+0.589** |

> **口径说明**：`Step 20` 在 40 个测试分子中共有 **39/40（97.5%）** 产出合法 SMILES，其中 36/40 为真正结构修改分子（其余 3 个与 Seed 相同，被 Reward 扣分 `-0.2`），表格中取更严格的 `valid_mod = 36/40`；`警示基团清除` 统计的是 40 个测试分子中原始 Seed 本身携带 PAINS/Brenk 警示的 27 个子集。

把四项核心指标摊开到同一张多维榜单里，能一眼看出从 `Base → Step 10 → Step 20` 的**全维度跃升**：

![MolOptBench 40 题四维性能榜单](./images/benchmark_leaderboard.png)

再看**轨迹完成度**与**单分子平均通过约束数**的堆叠拆解：

- Base 模型接上 RDKit 工具后有 **38/40 题以截断或漏输出失败（大片玫瑰红）**
- **而经过 20 步 PyTRIO PPO 训练后，39/40 题**稳定交付合法优化分子（大片鼠尾草绿），每题平均满足的药化约束数从 **0.23 项**跃升至 **3.05 项（13.3×）**：

![轨迹完成率与单分子平均满足约束数堆叠对比](./images/outcome_and_tool_stacked.png)

可以看出，仅仅使用了20 step的强化学习，我们大幅提升了4B模型在全维度的表现。

下面我们会讲一些细节。**不想深抠原理，想直接跑的朋友，可以直接跳到文末的「启动训练」一节。**


## 一个化学分子进入模型后，到底发生了什么？

很多初次接触 AI4Science RL 的同学最困惑的问题是：**“一个化学分子不是 3D 球棍吗？它到底怎么变成大模型能读懂的 token，工具反馈又怎么回流、哪些 token 真正参与了训练？”**

下面我们从四个层次把黑盒拆开。

### 训推Pipeline

在化学信息学中，任意小分子都可以无损编码为一行 ASCII 字符串——**SMILES**（例如阿司匹林是 `CC(=O)Oc1ccccc1C(=O)O`）。整条训练与推理管线如下图：

![MolOpt-Agent 端到端数据流](./images/pipeline_anatomy.png)

一粒分子的完整生命周期分为 5 步：

1. **输入编码**：把种子分子的 Canonical SMILES、当前 RDKit 初始诊断（QED / LogP / SA / MW / 警示基团清单）以及 5 项硬目标拼成 Turn-0 Prompt；同题 `group_size=6` 条轨迹共享同一份初始 Prompt，远端只需一次 prefill 就能采样出 6 个探索分支；
2. **远程采样提出假设**：`Qwen3.5-4B` 阅读当前化学痛点，输出简短的药化思考 + 结构化工具调用 `<tool_call><function=evaluate_molecule><parameter=smiles>...</parameter></function></tool_call>`，同时返回每个生成 token 的真实 ID 与采样对数概率 `old_logprobs`；
3. **本地 RDKit 毫秒级反馈**：本地 `RDKitToolExecutor` 在 5ms 内解析候选 SMILES，计算完整理化指标、PAINS/Brenk 警示、与 Seed 的 ECFP4 Tanimoto 相似度，并在 JSON 顶部附带剩余预算提示 `[Tool budget: 1/4 used, 3 remaining.]`；
4. **前缀直拼进入下一轮**：将 RDKit 返回的 JSON observation 包装为 `<tool_response>` 后**直接拼接到真实 token 序列末尾**，让模型基于客观实验数据继续改分子，直到满足目标或预算耗尽，输出 `<answer>优化后SMILES</answer>`；
5. **可验证打分与远端 PPO 更新**：本地根据最终 `<answer>` 计算防作弊 Reward，在同一题的 6 条轨迹内算出组内相对优势 $A_i = R_i - \bar{R}_{\text{group}}$，整条多轮轨迹压成 **1 个右移对齐的 `trio.Datum`** 提交远端 `forward_backward_async(loss_fn="ppo")`。


### Agentic RL带来的变化

空讲架构不够直观，我们直接把 **测试集里完全相同的 3 个未见分子** 拿出来，并排对比在「输入 Seed SMILES」后，「训练前 Base + RDKit」与「训练后 MolOpt-RL Step 20」的真实输出：

![同一批测试分子 Before vs After 实测对照](./images/before_after_same_molecules.png)

看这三个真实案例，你会直观感受到 Agentic RL 带来的质变：

- **案例 A**：原始分子脂溶性严重超标（`LogP = 4.51 > 3.5`）且类药性不足（`QED = 0.582`）。

  - 训练前 Base 模型调了 4 次工具依然陷入纠结，超时截断拿了 `-0.500`；
  - 训练后的 MolOpt-RL 精准完成“降脂溶 + 裁多余苯环 + 甲基化微调”，交出 **`QED = 0.804 / LogP = 3.02 / Sim = 0.569`** 的满分答卷。
- **案例 B**：原始分子同时带着 **硫脲 (`C=S`) 和碘代芳环 (`-I`) 两处结构警示**（`Alerts = 2`），`QED` 仅 `0.470`。

  - Base 虽然尝试改过但未满足全部约束；
  - MolOpt-RL 在 3 轮内将 `C=S → C=O` 并脱除重原子碘，**警示直接清零（`2 → 0`），`QED` 暴涨 `+0.337` 至 `0.806`，合成更简单（`SA 1.95 → 1.68`）**。
- **案例 C**：原始分子带有活性烯丙基与硫醚警示（`Alerts = 1`）。

  - Base 再次超时截断失败；
  - MolOpt-RL 将 `N-烯丙基` 替换为 `N-甲基`、将 `-S-` 硫醚键替换为 `-O-` 醚键，**`QED` 飙升 `+0.436` 至 `0.916`**，5 项全绿！


### 2D 可视化：模型是怎么一步步“雕琢” 分子的？

我们把案例 A（`zinc250k_00055`）的真实多轮轨迹画成 **MCS 骨架对齐的 2D 分子进化条**（核心骨架朝向完全锁定，每一步新改动的官能团自动用珊瑚橙/翠绿色高亮）：

![Top-1 测试分子 zinc250k_00055 四轮实测进化过程](./images/evolution_top1_zinc250k_00055.png)

我们可以很直观地看到每一轮模型“输入了什么 → 看到了什么 → 改了什么”：

1. **Seed（起点）**：`CCn1ncc2c(C(=O)Nc3cccc(F)c3)cc(-c3ccccc3)nc21`，吡唑并吡啶酰胺骨架，`QED=0.582`，`LogP=4.51`（脂溶性超标 1.01）。
2. **Round 2（第一次试探：极性基团替换）**：模型先把间位氟原子 `-F` 换成极性酚羟基 `-OH`，调用 RDKit 后收到反馈——`LogP` 降到了 `4.08`（方向对了但仍超标 `3.5`），`QED` 停在 `0.576`。
3. **Round 3（关键破局：果断裁减亲脂大环）**：模型读懂了 RDKit 的 `LogP still > 3.5` 诊断，大刀阔斧地把吡唑并吡啶环上外挂的整个大体积苯环裁减为甲基 `-CH3`！RDKit 返回：`LogP` 一举跌入甜点区（`2.72`），`QED` 暴涨到 `0.778`，骨架相似度仍有 `0.597`——距离 `QED >= 0.80` 仅差临门一脚 `0.022`！
4. **Round 4（临门微调：酚羟基甲基化）**：模型没有大动干戈，只把刚刚引入的 `-OH` 甲基化为 `-OCH3`（减少 1 个氢键供体、微调脂水分配）。RDKit 返回 5 项全绿：**`QED=0.804`、`LogP=3.02`、`SA=2.02`、`Tanimoto=0.569`、`0 Alerts`**，模型收敛输出 `<answer>`，拿到满分 **`Reward = 1.000`**！

再看另一个极具药物化学美感的真实案例 **`zinc250k_00222`**（清除酰肼警示基团）：

![Top-2 测试分子 zinc250k_00222 消除警示基团进化过程](./images/evolution_top2_zinc250k_00222.png)

Seed 分子的 `QED=0.603`，带 1 处 `Oxygen-nitrogen`（酰肼 `-NH-NH-`）警示。

Round 2 模型先做左端杂环生物电子等排替换，把 `QED` 拉到 `0.793`，但 RDKit 提醒 `Alerts: 1` 依然存在；

Round 3 模型精准删去酰肼多余的 `-NH-` 变成干净的酰亚胺连接臂，瞬间实现 **`Alerts: 1 → 0 (Clean)`** 且 **`QED` 冲上 `0.894`**！


### 3D 可视化：3D 球棍构象与范德华表面

虽然 2D 平面结构能看清官能团编辑，但在真实药物分子与靶点蛋白结合时，靠的是 **3D 立体构象与分子表面积**。

我们对测试集优化前后的分子执行 **RDKit ETKDGv3 构象嵌入 + MMFF94 力场能量最小化**，直观对比 Before（靛蓝范德华表面）与 After（翡翠绿范德华表面）的空间形态变化：

![Top-1 测试分子 zinc250k_00055 3D 构象与范德华表面对比](./images/conformer_3d_top1.png)

可以看到，`zinc250k_00055` 原本向下突出、拉高脂溶性的大体积苯环被干脆地裁成紧凑甲基，右上方的疏水氟原子变成带极性氧原子的甲氧基，整粒分子的 3D 体积（分子量 `360.4 → 310.4 Da`）更紧致、理化性质全面进入口服药物甜点区。

把三个典型满分案例的 3D 构象放在一起看，从**去苯环降脂溶**、**消硫脲/碘代芳环双警示**到**消烯丙基/硫醚警示**的三维演化一目了然：

![MolOpt-RL 真实测试集 3D 构象演化画廊](./images/conformer_3d_showcase.png)

*想要亲手拖拽旋转三维分子，可直接用浏览器打开交互式 3Dmol.js 网页版：[best_3d_comparison.html](./images/best_3d_comparison.html)。*


## 数据集准备

### 药物数据集 ZINC250k

本次训练使用的数据集是ZINC250k（[`edmanft/zinc250k`](https://huggingface.co/datasets/edmanft/zinc250k)）是一个包含约 25 万个类药有机小分子的经典化学数据集，源自 ZINC 数据库子集（Chemical VAE 基准）。

每条样本除提供分子的 SMILES 结构表示及脂水分配系数（logP）、定量类药性（QED）和合成可及性评分（SAS）三项关键理化性质外，还额外包含 SELFIES 鲁棒字符串表示，广泛用于分子生成、条件优化、性质预测及化学语言模型评测。

![ZINC250k 数据集样本查看器（249k 行）](./images/zinc250k_dataset_viewer.png)

### 数据筛选与去重

`prepare_data.py` 从  [`edmanft/zinc250k`](https://huggingface.co/datasets/edmanft/zinc250k) 随机扫描 15,000 个单片段有机分子，按以下标准筛选并去重：

| 划分 | 规模 | 筛选条件与用途 |
|-|-|-|
| `data/train.jsonl` | 200 | 重原子数 `12–38`、`0.25 <= QED <= 0.62`、单片段合法 SMILES；用于 20 步 RL 在线采样 |
| `data/dev.jsonl` | 30 | 同分布独立切分，保留用于超参调优与早停验证 |
| `data/test.jsonl` | 40 | 严格盲测集（平均种子 QED `0.509`，其中 27/40 携带 PAINS/Brenk 警示结构），所有评测统一固定 |

> **选品直觉**：如果把 QED 本来就 0.85 的“好分子”放进训练集，模型随便改一个甲基就能过关，组内 6 条轨迹拿一样的满分，退化组率会飙升；筛选 `0.25–0.62` 区间（且 60%+ 带警示基团）能给多轮优化留足清晰可验证的梯度空间。


数据集的下载已经包含在我们仓库里的脚本中，直接到文末 **启动训练** 一节跑命令即可自动下载。


## 阻断 Reward Hacking

> 四道防线阻断Reward Hacking（`molopt/reward.py`）

在分子 RL 中，如果直接拿 `QED` 当奖励，模型 3 步之内就会学会两种作弊：要么不管输入什么都背诵咖啡因/阿司匹林（高 QED 但骨架相似度 `0.12`），要么把 Seed 原样抄回来骗 `Tanimoto = 1.0`。

我们的可验证 Outcome-Only 奖励设计了四道防线（且**绝不给工具调用次数本身加分**）：

1. **硬格式与化学合法性阶梯惩罚**：缺 `<answer>` 标签 `-0.5`；SMILES 非法或含盐/多片段 `-0.3`；原样抄写 Seed 未修改 `-0.2`。
2. **Tanimoto 相似度平方门控**（直接锁死“背已知好药”作弊）：

   $$g_{\text{sim}}(s) = \begin{cases} 1.0, & s \ge 0.40 \\ \left(\dfrac{s}{0.40}\right)^2, & s < 0.40 \end{cases}$$
3. **连续多目标加权 + 5 项全达标 Bonus**：

   $$R = g_{\text{sim}} \cdot \min\Big(1.0,\; 0.85 \cdot \big(0.45\,r_{\text{QED}} + 0.20\,r_{\text{LogP}} + 0.20\,r_{\text{SA}} + 0.15\,r_{\text{Alert}}\big) + 0.15 \cdot \mathbb{I}_{\text{allpass}}\Big)$$

用单元测试里的真实对照感受防线有多稳（种子分子为高脂溶硝基苯甲酰苯胺，QED `0.403`，Alerts `3`）：

| 模型策略 | 输出分子 | QED | Tanimoto | Alerts | `sim_gate` | 最终 Reward |
|-|-|-|-|-|-|-|
| 漏格式 / 截断 | 无 `<answer>` | — | — | — | 0.00 | **-0.500** |
| 瞎写非法 SMILES | `INVALID((SMILES` | — | — | — | 0.00 | **-0.300** |
| 躺平抄原题（No-op 作弊） | 原 Seed 不变 | 0.403 | 1.000 | 3 | 1.00 | **-0.200** |
| 背咖啡因（Reward Hacking） | `Cn1cnc2c1c(=O)n(C)c(=O)n2C` | 0.538 | **0.119** | 0 | **0.089** | **+0.056** |
| 真正药化优化（换 F + 缩链） | `COc1ccc(C(=O)Nc2ccc(F)cc2)cc1` | **0.902** | **0.412** | **0** | **1.000** | **+1.000** |


## 训练配置：20 步 PPO，23 分钟见效

核心训练配置如下：

| 项目 | 配置 |
|-|-|
| Base 模型 | `Qwen/Qwen3.5-4B`（原生支持 64K 上下文与工具调用） |
| 微调方式 | PyTRIO 远端 LoRA `rank = 32` |
| 算法与 Loss | PyTRIO 内置 `loss_fn="ppo"` + Clip-Higher（`clip_low=0.8, clip_high=1.28`） |
| 每步采样规模 | `batch_size = 4` × `group_size = 6` = 24 条多轮轨迹 / step（20 步共 480 条） |
| 交互预算 | `max_tool_calls = 4`，`max_tokens_per_turn = 768`，`max_trajectory_tokens = 6144` |
| 优化器 | `AdamParams(learning_rate=3e-5, beta1=0.9, beta2=0.95, grad_clip_norm=1.0)` |
| 框架与监控 | `pytrio==0.2.11` 全异步 API + `swanlab==0.10.6`（每 5 步自动上传分子进化图与帕累托图） |
| 实际总耗时 | **1415s（23.6 分钟）**，本地纯 CPU 运行，零 GPU 依赖 |

从 SwanLab 导出的真实 20 步训练动态如下：

![SwanLab 控制台：20 步训练动态（reward 五项指标）](./images/swanlab_dashboard_step20.png)

![SwanLab 20 步 PPO 训练动态总览（本地可视化）](./images/swanlab_training_curves.png)

*完整交互式曲线与训练期自动生成的 10 张分子进化/帕累托图像见* [*SwanLab 实验记录*](https://swanlab.cn/@ZeyiLin/pytrio-molopt-agent/runs/7sdd2nl8)*。*

四条曲线合在一起讲清了训练全过程：

- **A 图（Reward）**：前 4 步处于冷启动探索期（均值 `-0.17 ~ -0.44`），第 5 步突破零轴（`+0.300`），之后一路稳步抬升至 Step 19 的 **`+0.570`**，批次最高分多次触顶 **`+1.000`**。
- **B 图（有效分子率）**：`valid_smiles_rate` 从开局的 **25%** 飙升至末期的 **92%**，模型在十几步内就告别了“工具调不完就截断”的坏习惯。
- **C 图（退化组率与工具策略）**：最令人惊喜的一条曲线——**从 Step 9 到 Step 19 连续 11 步，`degenerate_group_rate` 全程为 `0%`**！连续多目标 Reward 让每一道题的 6 条轨迹都能拉开梯度，同时平均工具调用稳定在 `3.6–4.0` 次，充分利用预算却不越界。
- **D 图（防作弊红线校验）**：在 QED 维持高位的同时，平均 Tanimoto 相似度始终牢牢稳在 **`0.50–0.66`**，远高于 `0.40` 防作弊红线，证明模型是在真实保留核心骨架的前提下做精细修饰。


**另外，这一整次 20 步正式训练 + 4 组完整测试集评测，在 PyTRIO 上的实际总开销是 ¥13.52（约 1.9 美元）。**

下面是本次实验在 PyTRIO 控制台的真实会话账单截图：

![PyTRIO 控制台真实账单明细](./images/pytrio_billing.png)

将控制台账单与本次各实验会话逐一核对（共计 **7.06M tokens**）：

| 会话 ID | 对应实验阶段 | 实测 Token 用量 | 实际消费金额 | 说明 |
|-|-|-|-|-|
| `session_ioehvzqozwk4` | **20 步正式 PPO 训练**（`run_fz2xn58cqvcd`） | `5.77M` | **¥11.78** | 480 条多轮轨迹、2,228 轮对话、1,748 次 RDKit 调用 |
| `session_hlw1wzcrdvl4` | 评测 1：`Qwen3.5-4B`（Text-Only，40 题） | `44.57K` | **¥0.16** | 单轮盲猜，无工具交互 |
| `session_ne519wdyhqh0` | 评测 2：`Qwen3.5-4B`（Base + RDKit，40 题） | `425.51K` | **¥0.54** | 85% 陷入截断死循环，消耗较高 |
| `session_93q8dls5g1xy` | 评测 3：`MolOpt-RL` Step 10（40 题） | `429.44K` | **¥0.56** | 中期检查点多轮评测 |
| `session_detaizj1xyeu` | 评测 4：`MolOpt-RL` Step 20（40 题） | `394.68K` | **¥0.48** | **学会果断收敛，反而比 Base + RDKit 更省钱！** |
| **正式实验总计** | **20 步训练 + 4 组 40 题盲测** | **`7.06M`** | **¥13.52** | *(注：另含前期格式探针/2 步冒烟/单题诊断共 ¥0.20)* |

![PyTRIO 真实账单与 20 步训练 Token 构成拆解](./images/pytrio_cost_breakdown.png)

从这份真实账单中能看出多轮 Agentic RL 两个非常直观的成本规律：

- **本地科学工具零算力空转**：本地 CPU 执行 1,748 次 RDKit 诊断的等待时间在 PyTRIO 上完全不计费（只按实际处理的 token 结算），普通笔记本花 **¥11.78** 就能跑完一轮完整多轮 RL 训练，平均每跑完一组 40 题多轮评测只花 **¥0.48 ~ ¥0.56**。
- **多轮 Prefill 是主要 Token 构成**：

  - 在训练消耗的 `5.77M tokens` 中，真正进入 PPO 反向传播的 `Train tokens` 仅占 `0.25M`（4%）、采样生成的 `Sample tokens` 占 `0.50M`（9%），其余 `~5.02M`（87%）来自 2,228 轮交互的累计上下文 Prefill。
  - 因此控制 `max_tokens_per_turn`、关闭冗余长思考，并在每轮保持严格 token 前缀连续以复用服务端 KV Cache，是多轮 Agentic RL 控成本最关键的手段——连评测都能看到效果：**`MolOpt-RL Step 20` 学会及时收敛后，Token 用量从 Base 的 `425.51K` 降到 `394.68K`，评测费反而更低（`¥0.54 → ¥0.48`）！**


## 复盘：模型只接工具为什么会翻车？还有哪些瓶颈？

### 工具 ≠ 智能体：RL 真正教会了模型什么？

把 `MolOpt-RL Step 10` 与 `Step 20` 在 40 个未见测试分子上的 **QED–SA 成药甜点区迁移图** 放在一起对比：

![Step 10 vs Step 20 测试集 QED-SA 成药甜点区迁移对比](./images/pareto_before_after.png)

结合前文的三组评测表，可以看到两个非常清晰的阶段性跃迁：

1. **第一阶段（Step 0 → Step 10）：学会“预算管理与按时交卷”**。Base 模型接上 RDKit 工具后有 **85%** 会死循环超时；训到 Step 10 时截断率腰斩到 **37.5%**，有效分子产出从 2 个涨到 21 个，Reward 由负转正（`-0.429 → +0.145`）。
2. **第二阶段（Step 10 → Step 20）：学会“多目标平衡与清除警示”**。截断率归零（**0.0%**），39/40 产出合法分子，几乎所有箭头都朝左上角的绿色成药甜点区（高 QED、低 SA）集中发力；5 项全达标分子从 2 个翻 3 倍到 **6 个（15.0%）**，警示清除率冲上 **55.6%（15/27）**。

### 看局限：为什么 5 项全达标是 15%，而不是 80%？

本次 20 步实验的天花板：

- **多目标同时过线的“木桶效应”**：Step 20 在测试集上平均每题已满足 **3.05 / 5 项约束**，近一半分子（`47.5%`）实现了显著 QED 提升（`ΔQED >= +0.15`），超半数带毒分子（`55.6%`）成功清除了 PAINS/Brenk 警示；但要让一个 4B 模型在 4 步内把复杂多环 ZINC 分子的 **QED、Tanimoto、LogP、SA、Alerts 5 项指标同时压进严格区间**，常常只差最后一两步（例如 QED 到了 0.76 离 0.80 差一点，或 LogP=3.65 略超 3.5）。
- **算力预算克制**：本次教程示范仅跑了 **20 步 × 24 轨迹 = 480 条轨迹**（仅覆盖 200 条训练集约 0.4 个 epoch），且模型仍是 4B 轻量基座。
- **下一步可以考虑的最直接提分路线**：

  1. 将训练步数拉到 **60–100 步**（并适当扩大 ZINC-250k 训练集到 1000+ 分子）；
  2. 切换 PyTRIO 已支持的更大基座 **`Qwen/Qwen3.8-27B`**（拥有更强的有机化学先验与合成可及性直觉）；
  3. 放宽多轮预算到 `max_tool_calls = 6`，或在 `molopt/tools.py` 中接入真实靶点分子对接工具（AutoDock Vina / QSAR 代理模型），从理化性质优化进阶到**靶点特异性先导药物优化**。


---

## 启动训练

复现实验之前，先Clone本仓库：

```bash
git clone https://github.com/Zeyi-Lin/Agentic-RL-RDKit-PyTRIO
```

本章[仓库](https://github.com/Zeyi-Lin/Agentic-RL-RDKit-PyTRIO)的目录结构：

```text
PyTRIO for Science/
├── pyproject.toml                       # uv 依赖与 pytest 配置
├── configs/
│   └── v1.yaml                          # 本篇教程 v1 实验配置（数据、训练、评测一体化）
├── prepare_data.py                      # ZINC-250k (HF) / 离线精选库数据切分
├── train.py                             # PyTRIO 全异步多轮 Agentic RL (PPO) 训练脚本
├── eval.py                              # 固定测试集并发评测（text-only / tool-use）与出图
├── demo_visualize.py                    # 零 API 离线 2D/3D 分子可视化演示
├── scripts/
│   ├── generate_tutorial_figures.py     # 一键复现榜单、训练曲线与 Before/After 2D 图表
│   └── generate_extra_figures.py        # 一键复现化学闭环图、PyTRIO 成本图与 3D 构象画廊
├── molopt/
│   ├── config.py                        # YAML/JSON/TOML 实验配置加载与 CLI 覆盖
│   ├── chemistry.py                     # RDKit 化学引擎（QED/LogP/SA/PAINS/Brenk/Tanimoto/MCS）
│   ├── tools.py                         # 本地工具后端（evaluate_molecule / compare_molecules）
│   ├── protocol.py                      # Qwen3.5 XML & JSON 工具解析 + 前缀保持续写模板
│   ├── reward.py                        # 防 Reward Hacking 四道防线可验证奖励
│   ├── rollout.py                       # 多轮异步状态机（首轮共享 ×G，分叉并发）
│   ├── training_utils.py                # 完整组 Advantage + Observation-Masked Datum + Micro-Batch
│   ├── data.py                          # 任务数据结构与 JSONL 读写
│   └── visualize.py                     # MCS 高亮 2D 进化条、QED-SA 图、3Dmol.js HTML 导出
├── tests/                               # 单元测试（化学引擎、防作弊奖励、前缀连续性、Mask 与配置）
└── docs/
    ├── tutorial.md                      # 本文
    └── images/                          # 教程全部实测图表与 3D 交互网页
```

开启训练（本篇教程的所有参数已固化在 [`configs/v1.yaml`](../configs/v1.yaml) 中，通过 `--config` 一键复现，且任意 CLI 参数均可覆盖配置项）：

```bash
# 0. 安装依赖并登录 PyTRIO 与 SwanLab
uv sync --extra dev
uv run trio login
uv run swanlab login    # 可选，离线记录请加 --swanlab-mode offline

# 1. 验证本地 RDKit 引擎与多轮 Mask 单测，生成离线可视化样例
uv run pytest -v
uv run python demo_visualize.py

# 2. 按 v1 配置下载并筛选 ZINC-250k 数据集（train=200 / dev=30 / test=40 -> data/v1/）
uv run python prepare_data.py --config configs/v1.yaml

# 3. 启动 v1 的 20 步正式 PyTRIO PPO 训练（先想试跑可追加 --steps 2 --batch-size 2 --group-size 4）
uv run python train.py --config configs/v1.yaml
```

完整复现三组评测与本教程全部配图：

```bash
# 1. 基线 A：Base Model 盲猜（Text-Only）
uv run python eval.py --config configs/v1.yaml --mode text-only --run-name base-text-only

# 2. 基线 B：Base Model + RDKit 多轮工具（未做 RL）
uv run python eval.py --config configs/v1.yaml --mode tool-use --run-name base-tool-use

# 3. 训练中期与末期检查点（路径见 outputs/v1/checkpoints.json）
uv run python eval.py --config configs/v1.yaml --mode tool-use --model-path "<STEP10_PATH>" --run-name molopt-rl-step10
uv run python eval.py --config configs/v1.yaml --mode tool-use --model-path "<FINAL_PATH>" --run-name molopt-rl-ppo \
  --compare-summaries outputs/eval_v1/base-text-only/summary.json outputs/eval_v1/base-tool-use/summary.json

# 4. 一键生成本教程全部出版级图表到 docs/images/
uv run python scripts/generate_tutorial_figures.py
uv run python scripts/generate_extra_figures.py
```


## 总结

这篇实战完整走通了 **AI for Science × PyTRIO Agentic RL** 的最小闭环，跑出了不错的效果。

更重要的是，我们用四组实测消融证明了一件事：**把科学计算工具接给小模型只是起点，真正让模型学会在有限实验预算内“看懂反馈、修改假设、消除警示并果断收敛”的，需要端到端的 Agentic RL。**

![谢谢你看到这里](./images/thanks_illustration.png)


## 后续探索方向

需要说明的是，**本次实验的核心目标是以极低成本“跑通闭环并验证方法有效性”**（仅用了 200 条训练集、20 步 PPO 与 4B 轻量基座），远未触及性能上限。

如果你想基于这套代码仓库继续深挖、做更贴近真实科研或发论文级别的探索，推荐以下三个方向：

1. **扩展数据规模与训练深度**

   - 将训练集从 200 条扩展到 **2,000–5,000 条**（覆盖 ZINC-250k 全分布、GuacaMol 或特定靶点先导化合物库，按 Murcko 骨架划分防数据泄漏），把训练步数从 20 步拉长至 **80–150 步**、工具预算放宽到 `max_tool_calls = 6`。
   - 借助 PyTRIO 的自定义损失函数 `forward_backward_custom`，进一步横向对比 **PPO**、**DAPO** 与 **GSPO** 在化学空间探索多样性与严格达标率上的差异。
2. **升级真实科学场景与工具后端**

   - 整套异步多轮训练框架与科学环境高度解耦——只需替换 `molopt/tools.py` 与 `molopt/reward.py`，即可将理化性质优化升级为更硬核的真实科研任务：
   
     - **靶点特异性药物优化**：接入 `AutoDock Vina` / `Gnina` 分子对接打分或 TDC（Therapeutics Data Commons）的 ADMET / 靶点活性代理模型，实现“类药性 + 结合亲和力 + 低毒性”联合优化；
     - **可合成性闭环**：接入逆合成规划工具（如 AiZynthFinder）做真实合成路径验证，替代单一的经验 SA Score；
     - **跨学科迁移**：直接复用到晶体材料逆向筛选（`pymatgen` + Materials Project）或物理定律符号发现（`scipy` / `sympy`）。
3. **换用更强基座模型与多模态能力（Stronger Backbones & Multimodal RL）**

   - 把基础模型切换为 PyTRIO 已支持的 **`Qwen/Qwen3.8-27B`**（拥有显著更强的有机化学先验与多步规划能力），或在 `Qwen/Qwen3.5-4B:peft:256k` （256k上下文）上开启 `--enable-thinking` 与更长上下文预算，观察强推理基座能把 5 项全达标率推升到怎样的高度。
   - 结合 PyTRIO 的 **多模态输入能力**，把每一轮生成的 2D 结构图、手性高亮图甚至真实核磁/红外光谱直接作为视觉 Observation 喂给模型，迈向真正的 **多模态 AI for Science Agentic RL**。

> **进阶实测更新**：关于方向 1 与方向 3（ZINC-250k 全分布 Murcko 零骨架泄漏划分、长程 RL 防崩塌 Reverse-KL、切换 `Qwen/Qwen3.8-27B` 及 RDKit Verifier Best-of-4 Test-Time Scaling）的完整实测与图表，已单独整理在 **[docs/experiments_v2_v3.md](./experiments_v2_v3.md)**。
