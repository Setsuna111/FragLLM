# FragLLM 蛋白质功能区域数据集构建与处理技术报告

- **数据源版本**：`UniProtKB/Swiss-Prot Release 2026_04`（官方发布日期 `2026-11-04`，仅使用 `reviewed:true` 人工专家审校库）；辅助化学本体 `EBI ChEBI chebi_lite.obo`（发布版 `chebi/258`，2026-12-17，SHA-256 `ee66a5e6d0ea3b183a477e062e7de7d6f598e1cc2848751385f956af739a9024`）。
- **代码目录**：`data_process_v2/`（Zenith 5 区 `/project/fileset/02012503/240307004/projects_dir/FragLLM/data_process_v2/` 与本地双端一致）。
- **数据目录**：Zenith 5 区 `/project/fileset/02012503/240307004/projects_dir/FragLLM/data_v2_swissprot/`（本地镜像 `data_v2_backup/`；2026-12-20 修订前旧版 Step 5 已归档保留为 `05_tasks_pre_rev_20261219/` / `04_final_dataset_pre_rev_20261219/`）。

---

## 一、整体处理流程与实测数据漏斗

数据集构建按以下 5 个标准步骤顺序执行：**① 原始 XML 解析与非连续配体口袋归并 $\rightarrow$ ② 时间边界物理切分与双池独立 `C70` 保真去重 $\rightarrow$ ③ 历史池 `>70%` 连通分量绑定、零丢弃 `85:5:10` 分层划分与训练相似度三档标定 $\rightarrow$ ④ 基于同蛋白 `FT + CC` 证据的 LLM 自然语言标签转写与五项程序校验 $\rightarrow$ ⑤ 三大下游核心任务（Referring / Grounding / Discovery）与同家族硬负例组装**。

```text
[Step 1] UniProtKB/Swiss-Prot 2026_04 原始全库解析与功能实例提取 (parse_and_extract_swissprot.py)
   576,073 条人工审校蛋白
     ├── 过滤无有效功能区域标注的蛋白（221,080 条）
     ▼
   354,993 条含有效功能区蛋白（1,201,616 个功能实例；非连续多段口袋 319,437 个；湿实验直证实例 30,696 个）
     │
[Step 2] 按入库时间（2025-01-01）物理切分双池 + 各自独立执行 C70 保真去重 (dedup_c70_mmseqs.py)
     ├── 历史池（created < 2025-01-01）：352,741 条蛋白
     │     ├── C100 精确序列合并：剔除 47,698 条跨物种 100% 同序列条目 → 305,043 条唯一历史序列
     │     └── MMseqs2 C70 (-c 0.8 --cov-mode 0) 聚为 130,756 簇，五级注释质量优选代表 + 湿实验/功能分化双豁免
     │         （剔除 172,191 条近亲冗余）→ 保留 132,852 条非冗余历史蛋白
     └── 时间前瞻池（created ≥ 2025-01-01）：2,252 条蛋白
           ├── 剔除与历史池 100% 精确同序列的重入库条目（16 条）及池内精确重复（8 条）→ 2,228 条全新唯一序列
           └── 独立执行 MMseqs2 C70 (-c 0.8 --cov-mode 0) 优选与双豁免（剔除 275 条冗余）→ 保留 1,953 条前瞻蛋白
     ▼
   合计保留 134,805 条高质量非冗余蛋白（479,038 个实例；非连续实例 105,054 个；湿实验直证实例 30,531 个，保留率 99.46%）
     │
[Step 3] 历史池 >70% 连通分量绑定 + 85:5:10 零丢弃分层划分 + 训练相似度三档标定 (split_dataset.py)
     ├── 时间前瞻池（1,953 条）全部独立归入 temporal_new（历史池 0 条 2025 后条目混入）
     ├── 历史池（132,852 条）经高灵敏度自检索（-s 7.5 --min-seq-id 0.70 -c 0.8）合并 1,570 条跨簇 >70% 边，
     │   组成 129,186 个严格 ≤70% 连通分量原子组，按湿实验金标准分层做 85 : 5 : 10 划分（丢弃样本数 = 0）：
     │     ├── train (85.00%) : 112,924 条蛋白（401,203 个实例，含 25,365 个湿实验金标准实例）
     │     ├── val   ( 5.00%) :   6,643 条蛋白（ 23,785 个实例，含  1,468 个湿实验金标准实例；对 train 最高相似度 0.70）
     │     └── test  (10.00%) :  13,285 条蛋白（ 46,748 个实例，含  2,866 个湿实验金标准实例；对 train 最高相似度 0.70）
     └── 事后高灵敏度检索（-s 7.5 -e 1000 -c 0.8 --cov-mode 0）标定每条评估蛋白相对 train 的最高序列相似度：
           ├── test 主表全集（严格 ≤70% 非冗余）   : 13,285 条蛋白（46,748 个实例，2,866 个金标准实例）
           │     ├── low_le30  (PID ≤ 30%)         :  2,721 条蛋白（10,268 个实例，  956 个金标准实例）
           │     ├── mid_30_50 (30% < PID ≤ 50%)   :  3,076 条蛋白（11,179 个实例，  665 个金标准实例）
           │     └── high_gt50 (50% < PID ≤ 70%)   :  7,488 条蛋白（25,301 个实例，1,245 个金标准实例）
           └── temporal_new 时间前瞻集（25–26 新增）:  1,953 条蛋白（7,302 个实例，832 个金标准；low: 762 | mid: 547 | high: 644）
     │
[Step 4] 基于同蛋白 FT + CC 原文证据的 LLM 自然语言标签转写与五项程序校验 (llm_label_rewriter_and_validator.py)
     ├── 全库 134,805 条蛋白分 27 个分片（DeepSeek-V4.1-Flash-1017）100% 完成转写，蛋白级校验通过率 99.94%（134,730 / 134,805）
     ├── KEEP（高质量有据自然语言实例） : 306,706 个实例（64.03%，覆盖 113,263 条蛋白；FT_PLUS_CC 216,756 + FT_ONLY 89,950；
     │                                    非连续口袋保留 104,683 / 105,054 = 99.65%，湿实验金标准保留 27,726 / 30,531 = 90.81%）
     ├── INSUFFICIENT_EVIDENCE（无据裸缩写/纯重复单元拦截）: 172,148 个实例（35.94%，Discovery 作为元信息保留）
     └── VALIDATION_REJECTED（校验未过淘汰）: 184 个实例（0.038%）
     │
[Step 5] 前置主序列坐标质控 + 三大下游核心任务与原则化同家族硬负例终态组装 (assemble_tasks.py)
     ├── 组装前 canonical 主序列坐标质控（--isoform-manifest）：剔除 86 个引用非 canonical 剪接异构体坐标的实例
     │   （含 83 个 KEEP [占 0.027%，覆盖 41 条蛋白及混合口袋 Q9H1K1_inst_02] + 3 个 INSUFFICIENT_EVIDENCE），
     │   产出可追溯清单 isoform_filtered_instances.jsonl；实余 478,952 个实例（306,623 KEEP）进入任务组装
     ├── 严格共享 uid_splits 主划分表（跨集蛋白与负采样供体零重叠；全库共 861,828 条任务样本）：
     │     ├── Referring（局部掩码 → 语境功能描述）: 306,623 条（train 256,199 | val 15,180 | test 29,895 | temporal_new 5,349）
     │     ├── Grounding（功能查询 → 多段掩码/拒答）: 441,950 条（阳性 287,267 [65.0%，含同注释多目标合并 10,346 条]
     │     │                                         + 原则化拒答阴性 154,683 [35.0%：同家族硬负例 77,342 + 跨家族负例 77,341，零缺口]）
     │     └── Discovery（纯序列 → 全区域掩码+描述）: 113,255 条（train 94,877 | val 5,539 | test 11,156 | temporal_new 1,683；
     │                                               ignore_spans 仅作离线分析元信息保留，单实例分割训练损失不屏蔽）
     └── 内置终态流式硬审计（零跨集穿透、零异构体残余、零坐标越界、零坐标/编号泄题）+ 200 条分层抽检报告 (audit_samples.md)
```

---

## 二、各步骤详细处理规则与数学定义

### Step 1：原始 Swiss-Prot 解析、功能特征过滤与非连续口袋归并
- **实现脚本**：`data_process_v2/parse_and_extract_swissprot.py`
- **输出产物**：`data_v2_swissprot/01_extracted/proteins_with_instances.jsonl.gz`、`extract_summary.json`

1. **原始全库解析**：
   - 按序列长度划分为 15 个互不重叠的完备区间获取 `UniProtKB/Swiss-Prot 2026_04` 全部 `576,073` 条 `reviewed:true` XML 记录，逐分片核验条目数与官方总数严格一致，按主 `accession`（`uid`）唯一化。
2. **蛋白级元数据与生化注释（`CC`）提取**：
   - 提取完整氨基酸序列 `sequence`（长度 $L$）、推荐蛋白名、物种、入库日期 `created`（标记 `created >= "2025-01-01"` 为 `is_temporal_new`）；
   - 提取 `<dbReference>` 中的 `InterPro` 与 `Pfam` 编号列表（仅用作后台同家族硬负例采样与“同家族异功能”评测分组索引，不将静态家族名称用作监督标签）；
   - 从整蛋白 `<comment>` 中仅保留 **7 类生化机制相关段落**存入 `cc_texts`：`function`、`catalytic activity`（含 `<reaction><text>` 化学反应方程与生理方向）、`cofactor`（含辅因子名与 `<text>` 结合说明）、`activity regulation`、`subunit`、`domain`、`PTM`。
3. **局部特征（`FT`）筛选准则**：
   - **保留的 9 类功能 `<feature type="...">`**：`active site`、`binding site`、`site`、`region of interest`、`short sequence motif`、`DNA-binding region`、`zinc finger region`、`domain`、`repeat`。
   - **过滤条件**：
     - 剔除二级结构（`helix`, `strand`, `turn`）、链范围（`chain`, `peptide`, `signal peptide`, `propeptide`）、突变与多态性（`mutagenesis site`, `sequence variant`, `sequence conflict`）、拓扑/跨膜纯定位段（`transmembrane region`, `topological domain`）及纯组分偏置段（`compositionally biased region`）；
     - 剔除 `<location>` 缺失精确位点、带模糊边界属性（`status in {"uncertain", "less than", "greater than", "unknown"}`）、引用非 canonical 剪接异构体序列坐标（`location/@sequence` 非空且不属于主 accession 或 `<comment type="alternative products">` 中 `<sequence type="displayed"/>` 对应的 canonical 异构体 ID；注：该拦截于 2026-12-20 补入 `parse_and_extract_swissprot.py` 面向未来从零复现，对当前已冻结的 Step 1–4 产物则在 Step 5 组装前通过等价的主序列坐标质控清单完成剔除）或超出 $1 \le B \le E \le L$ 的残缺特征；
     - 在 `region of interest` 中，剔除 `description` 为空，或以 `"Disordered"` 开头且不含具体生化动作词的纯结构无序区。
4. **0-based 半开坐标表示与非连续配体口袋归并**：
   - **坐标转换**：将 UniProt 原生 1-based 闭区间 $[B, E]$ 统一转为 **0-based 半开区间 $[B-1, E)$**（单残基位点 $P$ 转为 $[P-1, P)$）。每个独立功能实例表示为有序不重叠子区间列表 $\text{spans} = [[s_1, e_1), [s_2, e_2), \dots, [s_m, e_m)]$（$0 \le s_1 < e_1 < s_2 < \dots < e_m \le L$），对应整蛋白长度上的单张二值残基掩码 $m \in \{0,1\}^L$。
   - **非连续口袋归并规则**：同一蛋白上所有 `type == "binding site"` 且带配体标识（`ligand_id` 或 `ligand_name` 非空）的特征，按四元组键确定性聚合：
     $$K_{\text{pocket}} = \big(\text{ligand\_id},\; \text{lower}(\text{ligand\_name}),\; \text{ligand\_label},\; \text{ligand\_part}\big)$$
     共享同一 $K_{\text{pocket}}$ 的多处不连续残基合并为**单个非连续功能实例**（相邻连续残基自动合并，中间非接触背景残基不填充）；同蛋白结合多个同种离子/配体时，因原生 `ligand_label`（如 `"1"` vs `"2"`）不同，$K_{\text{pocket}}$ 保持区分，自动形成多个独立口袋实例。全库 `400,038` 个配体结合口袋中有 **`319,437` 个（79.9%）** 为一维非连续多段口袋。
5. **湿实验金标准标记**：将特征证据键映射为 `ECO` 编号（归并口袋取并集），凡含 `ECO:0000269`（本蛋白文献湿实验直证）或 `ECO:0007744`（结构与文献联合直证）的实例标记 `is_experimental_gold = true`。

---

### Step 2：时间边界物理隔离与双池独立 `C70` 保真去重
- **实现脚本**：`data_process_v2/dedup_c70_mmseqs.py`
- **输出产物**：`data_v2_swissprot/01b_dedup_c70/proteins_c70_dedup.jsonl.gz`、`c70_dedup_manifest.jsonl.gz`、`c70_dedup_summary.json`

1. **严格时间优先物理切分**：
   - 首先按 `created < "2025-01-01"` 与 `created >= "2025-01-01"` 将全部 `354,993` 条有效蛋白物理拆分为完全隔离的**历史池（`352,741` 条）**与**时间前瞻池（`2,252` 条）**，确保 `2025-01-01` 之后的条目绝不进入或影响历史池的代表选举与后续训练/验证/常规测试划分。
   - 对时间前瞻池，先行剔除其氨基酸序列 `SHA-256`（`seq_hash`）已在历史池中 100% 原样存在的跨物种重入库条目（共剔除 `16` 条，在审计清单中记为 `dropped_temporal_exact_in_historical`），确保时间前瞻集均为 `2025-01-01` 前未曾出现的全新序列。
2. **两池各自独立执行 `C100` 精确合并与 `MMseqs2 C70` 保真去重**：
   - **五级注释质量排序键 `quality_key`（降序）**：① 湿实验金标准实例数 $\rightarrow$ ② 非空生化 `CC` 段落种类数 $\rightarrow$ ③ 功能实例总数 $\rightarrow$ ④ `CC` 文本总字符数 $\rightarrow$ ⑤ `uid` 字典序升序。
   - **`C100` 精确序列合并**：两池各自将 100% 同序列条目合并为 `quality_key` 最优的唯一代表（历史池得 `305,043` 条唯一序列，前瞻池得 `2,228` 条唯一序列）。
   - **`MMseqs2 C70` 双向覆盖聚类**：两池各自运行 `mmseqs easy-cluster --min-seq-id 0.70 -c 0.80 --cov-mode 0`（双向序列覆盖度均 $\ge 80\%$ 且序列一致性 $\ge 70\%$），历史池聚为 `130,756` 个簇（前缀 `H_`），前瞻池聚为 `1,934` 个簇（前缀 `T_`）。
   - **簇内代表选举与双项保真豁免**：
     - **主代表（`primary_rep` = `132,690` 条）**：每簇选 `quality_key` 第 1 名作为主代表；
     - **湿实验直证豁免（`exempt_experimental_gold` = `1,852` 条）**：簇内其余自带 `is_experimental_gold` 的成员全部豁免保留（全库湿实验金标准实例保留 `30,531 / 30,696 = 99.46%`）；
     - **近源功能分化豁免（`exempt_functional_divergence` = `263` 条）**：簇内其余出现新配体（不同 `ChEBI ID` / 配体名）或催化活性/失活假酶极性反转的成员豁免保留；
     - 其余近亲模板冗余（共 `172,466` 条）记入 `c70_dedup_manifest.jsonl.gz` 剔除。最终历史池保留 **`132,852` 条**，时间前瞻池保留 **`1,953` 条**，合计 **`134,805` 条**（较原始削减 `62.0%` 冗余）。

---

### Step 3：`>70%` 连通分量绑定、零丢弃 `85:5:10` 划分与训练相似度标定
- **实现脚本**：`data_process_v2/split_dataset.py`
- **输出产物**：`data_v2_swissprot/02_splits/uid_splits.jsonl.gz`、`split_summary.json`

1. **时间前瞻集独立归档**：时间前瞻池全部 `1,953` 条蛋白（`7,302` 个实例）直接归入 `split = "temporal_new"`。
2. **历史池 `>70%` 连通分量原子组构建（消除贪心聚类边缘穿透）**：
   - 因 `MMseqs2 easy-cluster` 为贪心中心聚类且簇内重选了最优注释代表与豁免成员，不同 `C70` 簇边缘成员间可能残留少量 `>70%` 相似对。
   - 在划分前，对历史池 `132,852` 条序列运行高灵敏度自检索 `mmseqs easy-search -s 7.5 -e 1000 --max-seqs 5000 --min-seq-id 0.70 -c 0.80 --cov-mode 0`，将所有双向覆盖 $\ge 0.80$ 且 `fident > 0.70` 的序列对（共检出并合并 `1,570` 条跨簇桥接边）与原 `c70_cluster_id` 通过并查集合并为 **`129,186` 个严格 `≤70%` 连通分量原子组**。
3. **`85 : 5 : 10` 分层划分（丢弃样本数 = `0`）**：
   - 将 `129,186` 个历史连通分量按是否含湿实验金标准分为两层，固定随机种子（`seed=42`）按蛋白配额精确划分为 `train : val : test = 85% : 5% : 10%`（同一连通分量绝不跨集拆分，历史池 `112,924 + 6,643 + 13,285 = 132,852` 条 100% 完整分配，`0` 丢弃）。
4. **事后训练相似度精确标定与双重程序硬断言**：
   - 将全部评估蛋白（`val`、`test`、`temporal_new` 共 `21,881` 条）对最终 `train` 全集（`112,924` 条）运行 `mmseqs easy-search -s 7.5 -e 1000 --max-seqs 5000 -c 0.80 --cov-mode 0`，记录每条评估蛋白在双向覆盖 $\ge 0.80$ 下相对 `train` 的真实最高序列一致性 `max_fident_to_train`，并赋予同源三档标签 `homology_tier`（`low_le30` / `mid_30_50` / `high_gt50`）与同家族标识 `has_same_ipr_in_train`。
   - **双重硬断言实测通过**：
     1. `train`、`val`、`test` 中 `created >= 2025-01-01` 的蛋白数 = **`0`**（零时间穿透）；
     2. `test` 与 `val` 相对 `train` 的实测最高双向覆盖相似度分别为 **`0.7000`** 与 **`0.7000`**（`>70%` 跨集穿透蛋白数 = **`0`**）。

#### 正式数据集划分与同源分层汇总表

| 数据集划分 / 同源分层 | 覆盖年份 | 相对 `train` 双向相似度 | 蛋白数 | 功能实例数 | 湿实验金标准实例数 | 评测定位 |
|---|---|---|---:|---:|---:|---|
| **`train`（训练集，85%）** | `< 2025` | — | **112,924** | **401,203** | **25,365** | 模型训练与模态对齐 |
| **`val`（验证集，5%）** | `< 2025` | 实测严格 `≤ 70.0%` | **6,643** | **23,785** | **1,468** | 训练期早停与超参选择 |
| **`test`（主测试集，10%）** | `< 2025` | 实测严格 `≤ 70.0%` | **13,285** | **46,748** | **2,866** | **论文综合主表（Main Benchmark）** |
| └─ `low_le30` | `< 2025` | `PID ≤ 30.0%` | *2,721* | *10,268* | *956* | **暮光区低同源 / OOD 核心泛化子集** |
| └─ `mid_30_50` | `< 2025` | `30.0% < PID ≤ 50.0%` | *3,076* | *11,179* | *665* | 远源同源（HMM 边界区）分层子集 |
| └─ `high_gt50` | `< 2025` | `50.0% < PID ≤ 70.0%` | *7,488* | *25,301* | *1,245* | 近源同源分层子集 |
| **`temporal_new`（时间前瞻集）** | `2025–2026` | 全梯度（`≤30%`: 762 / `30–50%`: 547 / `>50%`: 644） | **1,953** | **7,302** | **832** | **零预训练污染时间前瞻外推集** |
| **全库总计** | — | — | **134,805** | **479,038** | **30,531** | `dropped_proteins = 0` |

---

### Step 4：基于 `FT + CC` 逐字证据的 LLM 自然语言转写与五项校验
- **实现脚本**：`data_process_v2/llm_label_rewriter_and_validator.py`
- **输出产物**：`data_v2_swissprot/03_pilot/`（样板验证）及 `04_llm_shards/`（全量分块断点续传）

1. **单蛋白全语境打包输入**：每次请求输入 1 条蛋白的元信息、全部 7 类 `cc_texts` 原文及该蛋白全部候选功能实例，严格限定模型仅根据所给 `[RAW FT]` 与 `[THIS PROTEIN'S CC]` 输出结构化 JSON（`status`, `source_basis`, `evidence_quote`, `referring_description`, `grounding_query`, `rejection_reason`）。
2. **五项自动化程序校验器 + 错误反馈重试（最多重试 2 次）**：
   - **校验 1（结构与实例对齐）**：合法 JSON、`instance_id` 100% 一一对应、保留项描述（6–110 词）与查询（5–65 词）完整成句且禁含残基坐标；
   - **校验 2（`CC` 逐字子串核验防脑补）**：凡 `source_basis == "FT_PLUS_CC"`，返回的 `evidence_quote`（$\ge 15$ 字符）归一化后必须 100% 是该蛋白 `cc_texts` 原文的真实逐字子串；同时对 $\le 3$ 词且无明确生化动作或配体的裸缩写/短名词（如 `'SMB 1'`, `'Hinge'`），禁止走 `FT_ONLY`——若本蛋白 `CC` 无逐字证据解释其功能，必须标记 `INSUFFICIENT_EVIDENCE` 剔除；
   - **校验 3（防空洞套话模板）**：拦截无具体生化动作、底物、配体或互作对象的万能废话模板；
   - **校验 4（核心配体与失活极性保真 + 同蛋白多区域防复读）**：原生 `ligand_name`（或标准化学同义名）必须在描述中保留；原文声明 `catalytically inactive / pseudokinase / lacks activity` 的实例必须保留非催化/失活极性；同蛋白不同功能区严禁复制粘贴同一句整蛋白描述（词级 Jaccard $< 0.92$）；
   - **校验 5（Grounding 查询防泄题）**：查询中禁含残基坐标、`IPR/Pfam` 编号或未解释的大写裸缩写。
3. **全库 27 个分片（`134,805` 条蛋白 / `479,038` 个候选实例）实测转写与校验统计**：
   - **调用模型与完整性**：`DeepSeek-V4.1-Flash-1017`（开启思维链，`temperature=0.2`；超过 30 个实例的超长多结构域蛋白自动按 30 实例子批请求并保序合并），`27` 个分片 `134,805 / 134,805` 条蛋白 100% 对齐完成，蛋白级校验通过率 **`99.94%`**（`6.53%` 触发带错重试纠错）。
   - **终态实例三级分类**：
     - **`KEEP`（保留的高质量功能实例）**：**`306,706` 个（`64.03%`）**，覆盖 **`113,263` 条蛋白**——其中 `FT_PLUS_CC`（含本蛋白 `CC` 逐字证据引用）`216,756` 个（`70.67%`），`FT_ONLY`（明确化学配体结合位点或明确催化角色活性位点）`89,950` 个（`29.33%`）；一维非连续多段口袋保留 **`104,683 / 105,054`（`99.65%`）**，配体 `binding site` 保留 **`131,027 / 132,173`（`99.13%`）**，湿实验直证金标准实例保留 **`27,726 / 30,531`（`90.81%`）**；
     - **`INSUFFICIENT_EVIDENCE`（无 `CC` 依据的裸缩写/纯结构重复单元）**：**`172,148` 个（`35.94%`）**，主要是 `CC` 未解释具体生化机制的裸 `domain`（`58,035` 个）、裸结构 `repeat`（`55,806` 个）等，不在 Referring/Grounding 中生成无据文本，在 Discovery 任务中作为 `ignore_instances / ignore_spans` 元信息保留；
     - **`VALIDATION_REJECTED`（重试后仍未过五项硬校验淘汰）**：仅 **`184` 个（`0.038%`）**。
   - **各数据集划分的 `KEEP` 规模**：
     - `train`：**`94,885` 条蛋白 / `256,266` 个 `KEEP` 实例**；
     - `val`：**`5,539` 条蛋白 / `15,185` 个 `KEEP` 实例**；
     - `test` 主表全集：**`11,156` 条蛋白 / `29,905` 个 `KEEP` 实例**（其中 `low_le30`: `1,930` 蛋白 / `5,205` 实例；`mid_30_50`: `2,546` 蛋白 / `6,846` 实例；`high_gt50`: `6,680` 蛋白 / `17,854` 实例）；
     - `temporal_new`：**`1,683` 条蛋白 / `5,350` 个 `KEEP` 实例**。

---

### Step 5：前置主序列坐标质控、三大下游核心任务与原则化同家族硬负例组装
- **实现脚本**：`data_process_v2/assemble_tasks.py`
- **辅助离线依赖**：
  - `data_v2_swissprot/raw/non_canonical_isoform_instances.jsonl`（由原始 15 个 Swiss-Prot XML 分片确定的 86 条非 canonical `location/@sequence` 异构体实例清单）；
  - `data_v2_swissprot/raw/chebi_lite.obo`（官方 EBI ChEBI 本体 `chebi/258`，100% 覆盖数据集全部 1,105 个唯一配体 ChEBI ID，解析出 353 组化学上下位关系）。
- **输出产物**：`data_v2_swissprot/05_tasks/`（本地镜像 `data_v2_backup/04_final_dataset/`），含 `sequences.jsonl.gz`、`referring/*.jsonl.gz`、`grounding/*.jsonl.gz`、`discovery/*.jsonl.gz`、`isoform_filtered_instances.jsonl`、`assembly_summary.json`、`audit_samples.md`

全部下游任务严格共享 Step 3 的 `uid -> split` 主划分表（跨任务、跨划分蛋白重叠率 = `0`），并统一通过 `sequences.jsonl.gz` 按 `uid` 关联完整氨基酸序列：
0. **组装前 canonical 主序列坐标一致性校验（`--isoform-manifest`）**：
   - 在三路输入对齐校验之后、统计训练集配体集合与组装三大任务之前，依据原始 XML 扫描清单完整剔除全部 **86 个**引用非 canonical 剪接异构体坐标的实例（含 **83 个 `KEEP`** [占全部 KEEP 的 `0.027%`，分布为 `train 67 / val 5 / test 10 / temporal_new 1`，覆盖 41 条蛋白，含混合 canonical 与异构体坐标的 `Q9H1K1_inst_02`] 及 **3 个 `INSUFFICIENT_EVIDENCE`** [`train 1 / temporal_new 2`]），确保全部监督掩码严格对齐 canonical 主序列残基，并输出可追溯的 `isoform_filtered_instances.jsonl`。
1. **Referring（局部区域语境归因）**：
   - 输入整蛋白序列 + 单个 `KEEP` 实例的 0-based 半开区间列表 `spans`（对应二值掩码 $m \in \{0,1\}^L$，支持连续区间与一维非连续多段口袋），目标输出该区域在当前蛋白语境下的 `referring_description`，同步保留 `is_experimental_gold`、`ligand_id`（ChEBI）、`unseen_ligand_in_train` 等零评委原生硬事实锚点。全库共 **`306,623` 条**。
2. **Grounding（自由功能假设定位与显式拒答）**：
   - **阳性样本（65.0%，共 `287,267` 条，其中多目标合并样本 `10,346` 条）**：
     - 对同一条蛋白上的 `KEEP` 实例，满足以下任一条件时按 N→C 顺序合并为同一条多目标 Grounding 阳性样本（`num_targets >= 1`），消除 LLM 同义改写导致的同蛋白多目标监督冲突：① 归一化 `grounding_query` 字面完全一致；② 原始结构化标注六元组 `(ft_type, ligand_id, ligand_name, ligand_label, ligand_part, raw_ft_desc)` 完全一致，且同时通过四项防误合并护栏（`(ligand_id, ligand_name, raw_ft_desc)` 不全为空；极性与 DNA/RNA/锌指特异性一致；查询间无明确角色/方位/显式编号对立，如 `donor` vs `acceptor`、`N-terminal` vs `C-terminal`、`first` vs `second`、`pocket 1` vs `pocket 2`；`region of interest` / `domain` 在不同 `evidence_quote` 且查询实词零交集时不强行合并；组件合并做全对检验防止中性句桥接对立角色）。
     - 代表问句按确定性规则优先选取不含 `additional / another / other / second / third / further` 等承接词的首实例问句；同时将组内**全部原始实例**的归一化查询登记到 `ProteinIndex.queries` 中，防止负采样误抽同义问句。
   - **阴性拒答样本（35.0%，共 `154,683` 条：`hard_same_family` `77,342` 条 + `easy_cross_family` `77,341` 条，四划分零缺口）**：
     - **Split 内封闭供体采样**：每个 split 的阴性查询供体仅从**同一 split 内**其他蛋白采样（`donor.split == target.split` 且 `donor.uid != target.uid`），零跨集文本接触；
     - **原则化多级反假阴性硬过滤（无手工化学上位词表）**：
       1. **供体问句自洽门禁**：在 `make_donor()` 中，带具体配体的供体必须在其最终 `grounding_query` 中明确提及该具体配体（经 `query_mentions_ligand` 校验，仅允许去冠词与去方括号等纯形式归一化），若 LLM 将具体配体泛化省略（如把 `ATP` 写成 `"nucleotide-binding site"`）则不再作为负例供体放行；同理，极性反转放行分支（失活问句配活性蛋白、催化问句配失活蛋白）严格要求问句本身显式表达否定或催化含义，防止 `referring_description` 中的次要措辞误触发放行；
       2. **官方 ChEBI 本体 `is_a` 上下位关系互斥**：解析 `chebi_lite.obo`（`chebi/258`）的 `alt_id / replaced_by` 归一化与 `is_a` 有向无环图，只要供体与目标蛋白任意原始特征的 `ligand_id` 存在直接祖先-后代关系（如 `iron-sulfur cluster CHEBI:30408` ↔ `[4Fe-4S] cluster CHEBI:49883`、`a divalent metal cation CHEBI:60240` ↔ `Mg(2+) CHEBI:18420`、`a ribonucleoside 5'-triphosphate CHEBI:61557` ↔ `ATP/GTP`）即拒绝配对，同时不误伤同级兄弟配体（如 `ATP` vs `GTP`）；
       3. **全特征与整蛋白 `CC` 文本冲突排查 + 词边界特异性互斥**：基于目标蛋白全部原始非异构体候选特征（含 `KEEP`、`INSUFFICIENT_EVIDENCE`、`VALIDATION_REJECTED`）与整蛋白 `CC` 原文，校验 `raw_ft_desc` 互斥、配体文本/同义名全文排除、催化/假酶极性互斥、词边界正则 `\bdna\b / \brna\b / \bzinc[- ]finger\b` 特异性互斥（消除 `"internal"` 等子串误命中）以及非配体/非极性反转供体的核心实词零交集；
     - **同家族硬负例（50.0%）与跨家族负例（50.0%）**：`hard_same_family` 要求目标蛋白与供体蛋白共享至少 1 个 `InterPro` 或 `Pfam` 编号（优先采样同家族“活性酶 vs 假酶极性反转”与“同家族异配体/异辅因子”对），`easy_cross_family` 要求两者 `InterPro` 与 `Pfam` 编号交集严格为空。
3. **Discovery（无提示全序列功能区发现与描述）**：
   - 每个在异构体质控后仍含 $\ge 1$ 个 `KEEP` 实例的蛋白生成 1 条样本（共 **`113,255` 条**；零 `KEEP` 蛋白共 `21,550` 条，不生成空目标样本以防误抑制真实结构域）；
   - `target_instances` 按 N→C 顺序列出全部 `KEEP` 实例掩码与描述；Step 4 被标为 `INSUFFICIENT_EVIDENCE` 或 `VALIDATION_REJECTED` 的区域作为 `ignore_instances / ignore_spans` 保留在数据文件中**仅供离线分析参考**（因单实例定位中未解释大结构域常与合法 `KEEP` 活性/结合位点嵌套重叠，下游 `SwissProtV2Dataset` 与 `ProteinSAMV2` 训练损失不屏蔽 `ignore_spans`，避免将真实正监督掩码置零）。

#### 终态三大任务数据集样本规模汇总表

| 划分 | Referring 样本数 | Grounding 总数 | └─ Grounding 阳性（含多目标） | └─ 同家族硬负例 (`hard`) | └─ 跨家族负例 (`easy`) | Discovery 蛋白样本数 | 三任务合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`train`** | 256,199 | 369,486 | 240,166 (`8,678`) | 64,660 | 64,660 | 94,877 | **720,562** |
| **`val`** | 15,180 | 21,702 | 14,106 (`503`) | 3,798 | 3,798 | 5,539 | **42,421** |
| **`test`（主表）** | 29,895 | 43,211 | 28,087 (`952`) | 7,562 | 7,562 | 11,156 | **84,262** |
| **`temporal_new`** | 5,349 | 7,551 | 4,908 (`213`) | 1,322 | 1,321 | 1,683 | **14,583** |
| **全库总计** | **306,623** | **441,950** | **287,267 (`10,346`)** | **77,342** | **77,341** | **113,255** | **861,828** |

---

## 三、标准复现命令（Zenith 5 区）

```bash
cd /project/fileset/02012503/240307004/projects_dir/FragLLM
MMSEQS="/project/fileset/02012503/240307004/env/mmseqs2/bin/mmseqs"

# 0. 运行全套 61 项离线回归单测
python3 -m unittest discover -s data_process_v2 -p "test_*.py" -v

# Step 1: 解析 Swiss-Prot 2026_04 原始 XML 分片并提取功能实例与非连续口袋
python3 data_process_v2/parse_and_extract_swissprot.py \
  --xml-inputs data_v2_swissprot/raw/shards \
  --out-dir data_v2_swissprot/01_extracted \
  --temporal-cutoff 2025-01-01

# Step 2: 按 2025-01-01 物理切分历史池与时间前瞻池，两池各自独立执行 C70 保真去重
python3 data_process_v2/dedup_c70_mmseqs.py \
  --instances-jsonl data_v2_swissprot/01_extracted/proteins_with_instances.jsonl.gz \
  --out-dir data_v2_swissprot/01b_dedup_c70 \
  --mmseqs-bin "$MMSEQS" \
  --temporal-cutoff 2025-01-01 \
  --min-seq-id 0.70 --coverage 0.80 --cov-mode 0 --threads 8

# Step 3: 历史池 >70% 连通分量绑定 + 85:5:10 零丢弃分层划分 + 训练相似度三档标定与双重硬断言
python3 data_process_v2/split_dataset.py \
  --instances-jsonl data_v2_swissprot/01b_dedup_c70/proteins_c70_dedup.jsonl.gz \
  --out-dir data_v2_swissprot/02_splits \
  --mmseqs-bin "$MMSEQS" \
  --temporal-cutoff 2025-01-01 \
  --train-ratio 0.85 --val-ratio 0.05 --test-ratio 0.10 --seed 42 --threads 8

# Step 4: LLM 自然语言标签转写与五项专属校验（分块断点续传示例）
python3 data_process_v2/llm_label_rewriter_and_validator.py run-rewrite \
  --input-jsonl data_v2_swissprot/01b_dedup_c70/proteins_c70_dedup.jsonl.gz \
  --output-jsonl data_v2_swissprot/04_llm_shards/shard_000.jsonl \
  --env-file /path/to/llm.env \
  --model deepseek-v4.1-flash \
  --workers 64 --max-retries 2 --shard-size 5000 --shard-index 0

# Step 5: 前置异构体坐标质控 + ChEBI 原则化负采样 + 组装 Referring / Grounding / Discovery 三大终态任务数据集与 200 条抽检报告
python3 data_process_v2/assemble_tasks.py \
  --proteins-jsonl data_v2_swissprot/01b_dedup_c70/proteins_c70_dedup.jsonl.gz \
  --splits-jsonl data_v2_swissprot/02_splits/uid_splits.jsonl.gz \
  --rewritten-dir data_v2_swissprot/04_llm_shards \
  --isoform-manifest data_v2_swissprot/raw/non_canonical_isoform_instances.jsonl \
  --chebi-obo data_v2_swissprot/raw/chebi_lite.obo \
  --out-dir data_v2_swissprot/05_tasks \
  --grounding-neg-ratio 0.35 --hard-neg-fraction 0.50 --seed 42 --audit-sample-count 200
```
