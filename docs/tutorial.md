# MolOpt-RL：一杯瑞幸，用 Agentic RL 训练一个药物分子优化 Agent

![MolOpt-RL：一杯瑞幸，用 Agentic RL 训练药物分子优化 Agent](./images/cover_molopt_rl.png)


> **代码与复现资源**
> 
> - 完整代码：https://github.com/TashanGKD/MolOpt-Agentic-RL
> - 训练与测试数据：https://modelscope.cn/datasets/testUser/zinc250k
> - 「他山绿宝书」见魔搭灵感流：https://modelscope.cn/gallery/Tashanworld/tashan-agent4s-cookbook
> - SwanLab：https://swanlab.cn/@ZeyiLin/pytrio-molopt-agent/v1/c6zf2f/runs/7sdd2nl8/chart
> - 复现成本：总计 **13.52 元**，不到一杯生椰拿铁的标准价
> - 本次智能体强化学习训练算力平台：https://pytrio.com


药物分子优化是AI4S领域的经典问题。

比如，在新药研发的**先导化合物优化（Lead Optimization）**阶段，药物化学家拿到的初始候选分子往往“浑身是毛病”：类药性偏低、脂溶性过高、合成难度大等等。这时，需要经过一系列的实验流程，来不断优化、改进这些分子。

于是我想，这个流程能不能用AI来做呢？

![MolOpt-Agent：用 PyTRIO 训练药物分子多轮优化 Agent](./images/molopt_agent_banner.png)

比如，我们可以通过 LLM + RDKit（一个常用的开源化学计算工具包）组成一个 Agent，让 AI 像人一样自动、多轮迭代式地完成药物分子优化，想来应该是没问题的。

不过，在实际上使用过程中，由于LLM对于垂类Science场景并没有经过足够的优化，往往表现不尽如人意。

但是好在，我们可以通过后训练来优化LLM在垂类Agent场景的表现，比如最近十分流行的Agentic RL（智能体强化学习），就是为这个场景而生。

说干就干！本次教程我们以 药物分子优化 为主题，通过Agentic RL来优化 **Qwen3.5-4B**，来验证方法的可行性。

另外，由于Agentic RL在传统GPU上训练存在**上手门槛高、算力需求大**的问题，并不友好。

所以本次实验通过调用 PyTRIO 的Training API的方式完成。PyTRIO 是一个专为LLM后训练（监督学习、强化学习）设计的训练API（兼容Tinker API），在一台普通笔记本电脑上就可以轻松完成原本复杂Agentic RL的训练。

![PyTRIO 品牌标识](./images/pytrio_logo.png)

先来看看实验结果：一共跑了 **20 Step，就在 40 个完全未见的 ZINC-250k 盲测先导化合物上：**

1. 有效修改分子产出率从 **`5.0%` 飙升至 `90.0%`**（合法 SMILES 率 `97.5%`）
2. 5 项严苛药物化学约束同时达标率提升 **6 倍（`2.5% → 15.0%`）**
3. 含毒警示基团的清除率达到 **`55.6%`**
4. 多轮截断死循环率从 **`85.0%` 直接压到 `0.0%`**。

![MolOptBench 40 题四维性能榜单](./images/benchmark_leaderboard.png)

成本也非常便宜，训练只花费 11.78元、评估 ¥1.74元，总计 ¥13.52。

很开心，不到一杯瑞幸生椰拿铁钱，我们就得到了一个能调用 RDKit 完成药物分子优化的Agent模型。


## 背景与核心概念：什么是药物分子优化的 Agentic RL？

在**先导化合物优化**阶段，药物化学家拿到的初始候选分子往往“处处漏水”：类药性（`QED`）偏低、脂溶性（`LogP`）过高导致难以口服吸收、合成难度（`SA Score`）偏大，甚至带着 PAINS/Brenk 毒性警示基团（如硝基、硫脲、酰肼、Michael 受体）。

在化学信息学中，任意小分子都可以无损写成一行 ASCII 字符串——**SMILES**（例如阿司匹林就是 `CC(=O)Oc1ccccc1C(=O)O`），这样大语言模型就能像读写文本一样读写分子结构。

![阿司匹林的 2D 化学结构与 SMILES 编码对应示意](./images/smiles_illustration.png)

本次实验要做的事很明确：给定一个初始种子分子（Seed SMILES），要求模型在**保留核心骨架**的前提下迭代修改它，同时满足以下 **5 项硬目标**：

- 类药性：`QED >= 0.80`（越高越好）
- 骨架保留：与种子分子的 Morgan Tanimoto 相似度 `>= 0.40`（且必须与种子不同）
- 脂溶性：`1.0 <= LogP <= 3.5`
- 合成可及性：`SA Score <= 3.5`（越低越容易合成）
- 安全性：`0` 个 PAINS/Brenk 结构警示

### “Agentic” 到底指什么？

真实药物化学家优化分子时，从来不是看一眼就“一锤定音”，而是“提出假设 → 计算/实验验证 → 根据结果再改官能团”的迭代过程。

所谓 **Agentic（智能体化）**，就是把大模型放进这样一个“**观察 → 推理与决策 → 调用外部工具 → 读取反馈 → 迭代或终止**”的多轮闭环里，由模型自己根据环境变化决定下一步动作：

- **有明确角色与行为边界**：通过 System Prompt 规定它扮演药物化学家，按“每轮提出 1 个具体修改、基于结果迭代、达标或预算归零立即交卷”的协议工作。
- **能主动调用确定性工具**：不再靠参数记忆硬算 `QED` / `LogP` 或赌自己没写错括号和化合价，而是把候选分子交给本地 `RDKit` 实时计算、拿到客观数据。
- **能基于反馈动态规划与止损**：下一轮怎么改不是写死在代码里的固定流水线，而是由模型根据上一轮报错或指标差距临场判断——例如 `LogP` 仍超标就继续裁亲脂基团，警示基团没消掉就定向替换——并在**最多 4 次工具调用**的有限预算内自主决定“继续试探”还是“立即停手输出 `<answer>`”。

![Agentic 多轮决策闭环示意图](./images/agentic_loop_diagram.png)

### 从基础模型到 Agentic RL 的三阶段演进

但当我们把这件事直接丢给通用的 4B 小模型时，会出现两种典型的翻车现场：

- **不给工具，让模型纯输出（`Text-Only`）**：模型全靠记忆盲改 SMILES，要么括号/环编号写错直接非法，要么盲改一轮离目标还差十万八千里；
- **给模型工具，但没做后训练（`Base + RDKit`）**：结构上已经是一个 Agent，模型也确实会调 `RDKit`，但它不知道什么时候该止损、怎么按反馈逼近多目标——实测 **85.0% 的测试分子都会陷入反复试探直到耗尽预算被截断**，连最终答案都交不出来。

**搭好交互闭环只是“Agentic”，把闭环里的多轮决策真正训聪明，靠的是后面的 RL。** 从基础模型到接入工具，再到 Agentic RL 的三阶段演进关系如下：

![从基础模型到 Agentic RL 的三阶段演进关系](./images/agentic_rl_evolution.png)

过去，Agentic RL 的门槛很高，既不利于算法验证也不利于教学。但 **PyTRIO + 本地科学计算引擎（`RDKit`）** 的组合，恰好把 AI for Science 的强化学习门槛打到了地板：

- **算力与仿真解耦**：本地不需要任何显卡，普通 CPU 跑 `RDKit` 单次只要 **< 5ms**；大模型的并发多轮采样、PPO 反向传播和 LoRA 权重存储全部交给 PyTRIO 远端完成。
- **天然可验证的稠密奖励（RLVR）**：没有容易被钻空子的主观打分模型，化学合法性、QED、LogP、SA、Tanimoto 相似度与 PAINS/Brenk 警示全部由确定性化学规则严格计算。

所以我们选择用 PyTRIO 来完成这次教程实验。


## 先看实验效果：从指标跃升到分子进化

我们在完全相同的 40 个未见 ZINC-250k 测试分子、相同采样参数与相同工具预算（最多 4 次 `RDKit` 调用）下，对比了 4 个模型/权重（四维柱状榜单见文首）：

| 模型 / 检查点 | 5 项全达标 (`strict_pass`) | 有效修改分子 (`valid_mod`) | 显著提 QED (`ΔQED≥0.15 & Sim≥0.4`) | 警示基团清除 (`Alerts→0`, n=27) | 超时截断率 (`truncated`) | 平均满足约束 (满分 5) | 平均 Reward |
|-|-|-|-|-|-|-|-|
| `Qwen3.5-4B`（Text-Only） | 0.0% (0/40) | 5.0% (2/40) | 0.0% (0/40) | 0.0% (0/27) | 0.0% | 0.12 / 5 | -0.449 |
| `Qwen3.5-4B`（Base + RDKit） | 2.5% (1/40) | 5.0% (2/40) | 5.0% (2/40) | 7.4% (2/27) | **85.0%** | 0.23 / 5 | -0.429 |
| **MolOpt-RL（Step 10, PPO）** | 5.0% (2/40) | 52.5% (21/40) | 27.5% (11/40) | 44.4% (12/27) | 37.5% | 1.82 / 5 | +0.145 |
| **MolOpt-RL（Step 20, PPO）** | **15.0% (6/40)** | **90.0% (36/40)** | **47.5% (19/40)** | **55.6% (15/27)** | **0.0%** | **3.05 / 5** | **+0.589** |

> **口径说明**：`Step 20` 在 40 个测试分子中共有 **39/40（97.5%）** 产出合法 SMILES，其中 36/40 为真正结构修改分子（其余 3 个与 Seed 相同，被 Reward 扣分 `-0.2`），表格中取更严格的 `valid_mod = 36/40`；`警示基团清除` 统计的是 40 个测试分子中原始 Seed 本身携带 PAINS/Brenk 警示的 27 个子集。

再看**轨迹完成度**与**单分子平均通过约束数**的堆叠拆解：

- Base 模型接上 RDKit 工具后有 **38/40 题以截断或漏输出失败（大片玫瑰红）**
- **而经过 20 步 PyTRIO PPO 训练后，39/40 题**稳定交付合法优化分子（大片鼠尾草绿），每题平均满足的药化约束数从 **0.23 项**跃升至 **3.05 项（13.3×）**：

![轨迹完成率与单分子平均满足约束数堆叠对比](./images/outcome_and_tool_stacked.png)

### 同样本实测：Agentic RL 带来的变化

光看数字不够直观，我们直接把 **测试集里完全相同的 3 个未见分子** 拿出来，并排对比「训练前 Base + RDKit」与「训练后 MolOpt-RL Step 20」的真实输出：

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


### 2D 可视化：模型是怎么一步步“雕琢”分子的？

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

**不想深抠实现细节、想直接动手跑的朋友，可以直接跳到文末的「启动训练」一节；下面我们按从零搭建的顺序，一步步拆解这套 Agentic RL。**


## 实验设计：数据、工具、Prompt 与 RL 优化

### 数据集准备

本次训练使用的数据集是 **ZINC250k**（[ModelScope 镜像 `testUser/zinc250k`](https://modelscope.cn/datasets/testUser/zinc250k)，逐字节同步自 HuggingFace [`edmanft/zinc250k`](https://huggingface.co/datasets/edmanft/zinc250k)），它是一个包含约 25 万个类药有机小分子的经典化学数据集，源自 ZINC 数据库子集（Chemical VAE 基准）。

每条样本除提供分子的 SMILES 结构表示及脂水分配系数（logP）、定量类药性（QED）和合成可及性评分（SAS）三项关键理化性质外，还额外包含 SELFIES 鲁棒字符串表示，广泛用于分子生成、条件优化、性质预测及化学语言模型评测。

![ZINC250k 数据集样本查看器（249k 行）](./images/zinc250k_dataset_viewer.png)

在数据准备阶段，我们从 ZINC250k 中随机扫描 15,000 个单片段有机分子（脚本默认优先从 ModelScope 无损镜像下载，不可达时自动回退至 HuggingFace），按以下标准筛选并去重：

| 划分 | 规模 | 筛选条件与用途 |
|-|-|-|
| `data/train.jsonl` | 200 | 重原子数 `12–38`、`0.25 <= QED <= 0.62`、单片段合法 SMILES；用于 20 步 RL 在线采样 |
| `data/dev.jsonl` | 30 | 同分布独立切分，保留用于超参调优与早停验证 |
| `data/test.jsonl` | 40 | 严格盲测集（平均种子 QED `0.509`，其中 27/40 携带 PAINS/Brenk 警示结构），所有评测统一固定 |

> **选品直觉**：如果把 QED 本来就 0.85 的“好分子”放进训练集，模型随便改一个甲基就能过关，组内 6 条轨迹拿一样的满分，退化组率会飙升；筛选 `0.25–0.62` 区间（且 60%+ 带警示基团）能给多轮优化留足清晰可验证的梯度空间。

数据集的下载已经包含在仓库脚本中，直接到文末 **启动训练** 一节跑命令即可自动完成。

### RDKit 与两个本地工具

![RDKit 官方标识](./images/rdkit_logo.png)

**RDKit** 是药物研发与化学信息学领域最常用的开源工具包（C++ 核心 + Python 接口），你可以把它理解成大模型手边的“口袋化学计算器”——只要输入一行分子的 SMILES 字符串，它就能在本地 CPU 上按确定性化学规则，毫秒级完成结构合法性校验、理化性质计算、毒性警示基团筛查与相似度比对。

本次实验只基于 RDKit 给模型开放了 **2 个本地确定性工具**（单次耗时 `< 5ms`），不接入任何外部网络或额外打分模型：

| 工具名 | 必填参数 | 核心作用 | 典型使用时机 |
|-|-|-|-|
| `evaluate_molecule` | `smiles`（单个连通片段的候选 SMILES） | 校验分子合法性、计算完整理化性质与警示基团，并直接和种子分子比对、逐项检查约束 | **主力工具**，每提出一个新修改分子后立刻验证 |
| `compare_molecules` | `smiles_a`（参考 SMILES）、`smiles_b`（对比 SMILES） | 横向对比任意两个分子的指纹相似度、骨架相似度、最大公共子结构（MCS）占比与性质差值 | 需要比较**两个候选版本**（而非只对比种子）时按需使用 |

简单来说，`evaluate_molecule` 相当于“**单分子体检 + 逐项判卷**”：检查候选 SMILES 是否合法（写错会直接报错，方便模型下一轮修正），合法则返回 `QED`、`LogP`、`SA Score`、PAINS/Brenk 警示基团、与种子分子的相似度变化，以及尚未达标项的诊断提示；`compare_molecules` 则相当于“**两版方案横向对比**”，用来查看任意两个候选分子的结构相似度、最大公共子结构占比与性质差值，辅助模型做取舍。此外，每轮最多执行 1 次工具调用（总预算 4 次），每次结果顶部都会附带剩余次数提醒，耗尽后若仍调用工具则直接截断结束。

### 喂给模型的 System Prompt（中文版）

准备好工具后，就需要用 System Prompt 告诉模型该怎么用。实际训练与评测时送入 `Qwen3.5-4B` 的是英文原版提示词（与仓库源码一致），为了方便阅读，这里给出本次 Agentic RL 实验完整对应的中文版：

> 你是一位资深药物化学家，负责在新药研发中优化先导化合物。
> 你的任务是迭代修改给定的初始种子分子（SMILES），使其同时满足所有目标类药性、理化性质、结构相似性与安全性标准。
>
> 工作流规则：
> 1. 你可以使用 RDKit 化学工具（`evaluate_molecule`、`compare_molecules`）。种子分子的性质已经在提示词中给出——**不要**浪费一次工具调用去重复评估未修改的种子分子；请直接提出你的第一个具体结构修改方案，并用 `evaluate_molecule` 进行测试。
> 2. 每轮推理保持简洁（2–4 句话），且每轮最多调用**一个**工具。收到工具返回结果后，分析哪些指标得到了改善、哪些仍违反约束，然后提出有针对性的药物化学修饰（例如：移除 PAINS/Brenk 警示基团、缩短亲脂长链、进行生物电子等排替换，或在保留核心骨架的前提下裁减过高的分子量）。
> 3. **不要**原样复制未修改的种子分子，也**不要**输出与种子分子 Tanimoto 相似度过低的无关分子。
> 4. 一旦所有目标全部通过——或者工具调用预算降为 0 时——立即停止调用工具，并在该轮严格将你的最佳规范 SMILES 放在 `<answer>SMILES</answer>` 标签内输出，且**不要**附带任何工具调用。

这 4 条规则各有明确用意：第 1 条避免白白烧掉本来就紧张的 4 次预算；第 2 条控住每轮篇幅与单步试错节奏，既方便追踪分子演变，也压低多轮上下文成本；第 3 条提前亮明防作弊红线；第 4 条约定清晰的终止信号 `<answer>`。

与之配套，每道题的**首轮用户输入（中文模板）**会直接把起跑线和 5 项硬目标摊开给模型：

> 请优化以下先导化合物：
> - 种子 SMILES：`{seed_smiles}`
> - 当前性质：QED = `{seed_qed}`，LogP = `{seed_logp}`，SA Score = `{seed_sa}`，MW = `{seed_mw}` Da
> - 当前结构警示：`{seed_alerts}`（无则为 `None`）
>
> 优化目标（需同时全部满足）：
> - 类药性：QED >= `0.80`（越高越好）
> - 骨架保留：与种子分子的 Morgan Tanimoto 相似度 >= `0.40`（且必须与种子不同）
> - 脂溶性：`1.0` <= LogP <= `3.5`
> - 合成可及性：SA Score <= `3.5`（越低越容易合成）
> - 安全性：`0` 个 PAINS/Brenk 结构警示
> - 工具预算：在给出 `<answer>SMILES</answer>` 之前，最多可调用 `4` 次 RDKit 工具。

至于消融对照里的 **`Qwen3.5-4B`（Text-Only）** 基线，我们不注入任何工具定义，首轮末尾改为提示“纯文本模式，无外部工具可用”，System Prompt 对应精简为（中文版）：

> 你是一位资深药物化学家，负责在新药研发中优化先导化合物。修改给定的初始种子分子（SMILES），使其同时满足所有目标类药性、理化性质、结构相似性与安全性标准。不要原样复制未修改的种子分子，并保留核心骨架，使 Tanimoto 相似度保持在要求阈值之上。简要说明你的药物化学修改思路，然后仅在 `<answer>SMILES</answer>` 标签内输出最终 SMILES。

### RL 目标与防作弊奖励设计

RL 的目标很直接：**固定上述工具、Prompt 与 4 次预算，更新 `Qwen3.5-4B` 的 LoRA 参数，让模型跑完多轮交互后，最终写进 `<answer>` 的分子拿到尽可能高的期望奖励** $\max_{\theta}\,\mathbb{E}_{x,\,\tau\sim\pi_\theta}[R(x,\tau)]$。

不同于照抄标准步骤的监督微调，这里**不规定中间怎么改**：每道题并发采样 `6` 条轨迹，用组内相对优势 $A_i = R_i - \bar{R}_{\text{group}}$ 驱动 PPO 更新（同分跳过），拉高高分轨迹、压低低分或截断轨迹的概率；同时将 Prompt 与 RDKit 返回值全部 mask，**梯度只回传到模型自己输出的推理、工具调用和最终答案上**。

为了防止模型靠“背咖啡因”或“原样抄回种子分子”钻空子，终稿奖励 $R \in [-0.5, 1.0]$ 设了**四道防线**：

1. **只奖终稿**：工具调用次数本身不加分，模型调工具纯粹是为了把最终答案改得更好。
2. **格式与合法性阶梯惩罚**：缺 `<answer>` 或截断 `-0.5`；SMILES 非法或含盐 `-0.3`；原样抄写未修改 `-0.2`。
3. **相似度平方门控**（锁死“背已知好药”作弊）：当 Tanimoto 相似度 $s \ge 0.40$ 时门控系数 $g_{\text{sim}} = 1.0$，否则按 $(s / 0.40)^2$ 迅速衰减。
4. **连续多目标加权 + 全达标 Bonus**：

   $$R = g_{\text{sim}} \cdot \min\Big(1.0,\; 0.85 \cdot \big(0.45\,r_{\text{QED}} + 0.20\,r_{\text{LogP}} + 0.20\,r_{\text{SA}} + 0.15\,r_{\text{Alert}}\big) + 0.15 \cdot \mathbb{I}_{\text{allpass}}\Big)$$

用单元测试里的真实样例看一眼效果（种子分子 QED `0.403`、Alerts `3`）：

| 模型策略 | QED | Tanimoto | Alerts | `sim_gate` | 最终 Reward |
|-|-|-|-|-|-|
| 漏格式 / 截断（无 `<answer>`） | — | — | — | 0.00 | **-0.500** |
| 非法 SMILES | — | — | — | 0.00 | **-0.300** |
| 原样抄种子（未修改） | 0.403 | 1.000 | 3 | 1.00 | **-0.200** |
| 背咖啡因（Reward Hacking） | 0.538 | **0.119** | 0 | **0.089** | **+0.056** |
| 真正药化优化（换 F + 缩链） | **0.902** | **0.412** | **0** | **1.000** | **+1.000** |

### 端到端训推 Pipeline

把上面的数据、RDKit 工具、Prompt 和奖励机制串到工程上，一粒分子在**远端 PyTRIO** 与**本地 CPU** 之间的完整训推数据流如下图：

![MolOpt-Agent 端到端数据流](./images/pipeline_anatomy.png)

整条管线分为 5 步：

1. **共享首轮编码**：将种子分子的 Canonical SMILES、初始性质诊断与 5 项硬目标拼成 Turn-0 Prompt；同题 `group_size = 6` 条轨迹共享同一份初始输入，远端只需一次 prefill 就能并发采出 6 个探索分支；
2. **远程采样提出假设**：`Qwen3.5-4B` 输出简短思考与结构化工具调用 `<tool_call><function=evaluate_molecule><parameter=smiles>...</parameter></function></tool_call>`，远端同时返回每个生成 token 的真实 ID 与采样对数概率 `old_logprobs`；
3. **本地 RDKit 毫秒级反馈**：本地工具执行器在 5ms 内完成计算，并在返回的 JSON 顶部拼上剩余预算提示 `[Tool budget: 1/4 used, 3 remaining.]`；
4. **前缀直拼进入下一轮**：将工具返回的 observation 包装为 `<tool_response>` 后**直接拼接到真实 token 序列末尾**（不重新分词改写历史），继续下一轮采样，直到模型输出 `<answer>优化后SMILES</answer>` 或触发截断；
5. **本地打分与远端 PPO 更新**：本地根据最终 `<answer>` 算 Reward 与组内相对优势 $A_i$，并将整条多轮轨迹压成 **1 个右移对齐的 `trio.Datum`**（Prompt 与工具返回位置 mask 为 0），提交远端 `forward_backward_async(loss_fn="ppo")` 完成参数更新。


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

*完整交互式曲线与训练期自动生成的 10 张分子进化/帕累托图像见* [*SwanLab 实验记录*](https://swanlab.cn/@ZeyiLin/pytrio-molopt-agent/v1/c6zf2f/runs/7sdd2nl8/chart)*。*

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


## 复盘：训练分几步见效？还有哪些瓶颈？

### 两阶段跃迁：Step 10 到 Step 20 发生了什么？

把 `MolOpt-RL Step 10` 与 `Step 20` 在 40 个未见测试分子上的 **QED–SA 成药甜点区迁移图** 放在一起对比：

![Step 10 vs Step 20 测试集 QED-SA 成药甜点区迁移对比](./images/pareto_before_after.png)

结合前文的四组评测主表，可以看到两个非常清晰的阶段性跃迁：

1. **第一阶段（Step 0 → Step 10）：学会“预算管理与按时交卷”**。Base 模型接上 RDKit 工具后有 **85%** 会死循环超时；训到 Step 10 时截断率腰斩到 **37.5%**，有效分子产出从 2 个涨到 21 个，Reward 由负转正（`-0.429 → +0.145`）。
2. **第二阶段（Step 10 → Step 20）：学会“多目标平衡与清除警示”**。截断率归零（**0.0%**），39/40 产出合法分子，几乎所有箭头都朝左上角的绿色成药甜点区（高 QED、低 SA）集中发力；5 项全达标分子从 2 个翻 3 倍到 **6 个（15.0%）**，警示清除率冲上 **55.6%（15/27）**。

### 当前局限：为什么 5 项全达标是 15%，而不是 80%？

本次 20 步实验的天花板主要来自两点：

- **多目标同时过线的“木桶效应”**：Step 20 在测试集上平均每题已满足 **3.05 / 5 项约束**，近一半分子（`47.5%`）实现了显著 QED 提升（`ΔQED >= +0.15`），超半数带毒分子（`55.6%`）成功清除了 PAINS/Brenk 警示；但要让一个 4B 模型在 4 步内把复杂多环 ZINC 分子的 **QED、Tanimoto、LogP、SA、Alerts 5 项指标同时压进严格区间**，常常只差最后一两步（例如 QED 到了 0.76 离 0.80 差一点，或 LogP=3.65 略超 3.5）。
- **算力预算克制**：本次教程示范仅跑了 **20 步 × 24 轨迹 = 480 条轨迹**（仅覆盖 200 条训练集约 0.4 个 epoch），且模型仍是 4B 轻量基座。具体的扩量、换更大模型与接入真实靶点工具的提分思路，统一整理在文末的 **后续探索方向** 一节。


---

## 启动训练

> **预算参考（PyTRIO 充值建议）**
>
> 按本文 `v1` 默认配置完整复现：20 步 PPO 训练实测约 **¥11.78**，下面 3 组测试集评测合计约 **¥1.18**（总计约 **¥13**；若先跑 2 步冒烟测试另加几毛钱）。考虑到采样长度略有随机波动，建议在 PyTRIO 账户中**充值 ¥15–20** 即可宽裕跑完全流程；本地 RDKit 计算无需显卡且免费，SwanLab 记录也可免费或离线使用。

复现实验之前，先 Clone 本仓库并进入目录：

```bash
git clone https://github.com/TashanGKD/MolOpt-Agentic-RL
cd MolOpt-Agentic-RL
```

本章[仓库](https://github.com/TashanGKD/MolOpt-Agentic-RL)的目录结构：

```text
MolOpt-Agentic-RL/
├── pyproject.toml                       # uv 依赖与 pytest 配置
├── configs/
│   └── v1.yaml                          # 本篇教程 v1 实验配置（数据、训练、评测一体化）
├── prepare_data.py                      # ZINC-250k (ModelScope / HF) / 离线精选库数据切分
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

完整复现三组评测：

```bash
# 1. 基线 A：Base Model 盲猜（Text-Only）
uv run python eval.py --config configs/v1.yaml --mode text-only --run-name base-text-only

# 2. 基线 B：Base Model + RDKit 多轮工具（未做 RL）
uv run python eval.py --config configs/v1.yaml --mode tool-use --run-name base-tool-use

# 3. 训练末期检查点（configs/v1.yaml 已固定最终权重名为 v1，将 <RUN_ID> 替换为训练结束日志或 outputs/v1/checkpoints.json 中的实际运行 ID）
uv run python eval.py --config configs/v1.yaml --mode tool-use --model-path "trio://<RUN_ID>/sampler_weights/v1" --run-name molopt-rl-ppo \
  --compare-summaries outputs/eval_v1/base-text-only/summary.json outputs/eval_v1/base-tool-use/summary.json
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
