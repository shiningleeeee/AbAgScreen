# AbAgScreen

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/shiningleeeee/AbAgScreen/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md) | [原理与结果解读（中文）](docs/GUIDE_zh.md) | [Interpretation guide (EN)](docs/GUIDE.md) | [IgDesign 评估](docs/IGDESIGN_BENCHMARK_zh.md)

> **第一次阅读结果表？** [原理与结果解读指南](docs/GUIDE_zh.md)（[English](docs/GUIDE.md)）介绍 ipTM、PAE 和 pLDDT，通过四个构象的算例解释 CSV 字段，并分别说明如何评估结合排序与表位定位。

**AbAgScreen** 是一套结合序列初筛与 3D 结构共折叠的抗体–抗原筛选和表位定位流程。Stage 1 使用配对 `IgBert` 与 `ESM-2 650M` 进行快速序列排序，Stage 2 调用 `Boltz-2.2.1`（可选搭配 `Chai-1 v2`）进行复合物共折叠与界面评估。仓库内置了 EBV（`gB`、`gH/gL[/gp42]`、`gp42`、`gp350`、`EBNA1`）和 CHIKV（`E3-E2-E1`）的参考抗原序列及无抗体 apo 模板，也可通过 `--custom_ag` 输入任意单链或多链抗原。

如果输入抗体已经过实验确认结合、目标是**条件表位定位**而非结合二分类，可通过 `--skip_stage1` 直接跳过一阶段进入结构预测。

---

## 流程概览

1. **Stage 1（序列初筛，可通过 `--skip_stage1` 跳过）**：使用 `Exscientia/IgBert`（配对重轻链输入）与 `facebook/esm2_t33_650M_UR50D` 提取表征，结合 `MultiSAAI-MC v3` 和 `CDR-DualEncoder v3` 集成打分。同时评估两个及以上靶点时，自动输出跨靶点相对边际（`rel_margin_<target>`）以提示整体基线偏高的抗体。
2. **Stage 2a（Boltz-2.2.1 共折叠）**：生成 Boltz-2 输入 YAML、目标任务清单 `stage2_manifest.csv`（含双引擎共用的 `sequence_digest`、模板内容 SHA-256、MSA 与采样配置摘要 `boltz_config_digest`）以及启用 `--emit_decoy_gfp` 时的独立对照清单 `stage2_decoys_manifest.csv`。支持同源多聚体共享实体（`id: [C, D, E]`）、无抗体 apo 模板、离线 `--local_msa_dir` / `--single_sequence_msa`（`msa: empty`）、GFP（`1EMA`）黏性诱饵以及在 `N-X-S/T` 位点附加共价 `NAG` 糖基。解析端以清单为主表 1-to-1 追踪每个预期任务（`OK`、`PARTIAL`、`FAILED`、`MISSING`、`STALE_MISMATCH`），仅在经 `.cif` 验证的蛋白链之间计算跨界面 `ipTM` 与对称 `PAE`（独立标注 `pae_status`：`OK`、`MISSING`、`TRUNCATED`、`CORRUPT`），不静默回退到全局 `iptm`（单独存于 `global_iptm_best`）。原有 `ab_ag_iptm_*` 列严格覆盖**全部抗原蛋白链**并报告最高分来源链对（`best_pair_chains`）；传入 `--score_ag_chains`（如 `C,D`）时另列指定目标链净界面指标（`target_ag_iptm_*`、`target_min_sym_pae_best`、`target_best_pair_chains`）。
3. **Stage 2b（可选 Chai-1 v2 与双模型融合）**：将 Boltz-2 生成的 `.csv` MSA 转换为按任务与内容哈希隔离的 `.aligned.pqt` 目录（配对键基于序列内容确定性生成，与任务顺序无关，源文件或 `max_unpaired` 变更自动失效缓存与续跑摘要），超过 `1,024 aa` 或 OOM 时自动启用逐模块 CPU 卸载，支持与 Boltz-2 一致的全抗原链及可选 `--score_ag_chains` 指标定义；融合采用外连接并校验主键唯一性与 `sequence_digest` 来源归属，显式区分 `BOTH_OK`、`B2_ONLY`、`C1_ONLY`、`BOTH_FAILED` 并保留上游 `parse_status` / `pae_status`，严格双模型融合列仅在 `BOTH_OK` 样本上计算，单模型回退秩单列于 `fallback_rank_score` / `score_source`。

---

## 安装与权重下载

### 1. 克隆仓库并下载 Stage-1 权重

```bash
git clone https://github.com/shiningleeeee/AbAgScreen.git
cd AbAgScreen

# 从 GitHub Releases 下载 Stage-1 权重（13 个 .pt 文件，约 152 MB；新云实例免 gh 可直接 curl）
curl -fSL https://github.com/shiningleeeee/AbAgScreen/releases/latest/download/abagscreen-checkpoints-v3.tar.gz -o abagscreen-checkpoints-v3.tar.gz
# 或: gh release download -p abagscreen-checkpoints-v3.tar.gz
tar -xzf abagscreen-checkpoints-v3.tar.gz && rm abagscreen-checkpoints-v3.tar.gz
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
```

### 2. 配置隔离环境

Stage 1（Python 3.12）与 Stage 2（Python 3.11）采用独立环境以避免依赖冲突：

```bash
bash scripts/setup_envs.sh              # 安装 Stage 1 与 Boltz-2.2.1
WITH_CHAI1=1 bash scripts/setup_envs.sh # 额外创建 Chai-1 v2 独立虚拟环境
```

上游公开权重（`facebook/esm2_t33_650M_UR50D`、`Exscientia/IgBert`、`Boltz-2` 及可选 `Chai-1 v2`）会在首次推理时自动下载。内置参考抗原 JSON 与 4 个 apo 模板已随包打包至 `abagscreen.resources`，离开仓库根目录也能直接调用 `abagscreen-predict` / `abagscreen-finetune`（Stage-1 `.pt` 权重仍通过 `--checkpoint_dir` 指定）。容器部署可使用 [Dockerfile](Dockerfile)（已配 `.dockerignore` 排除运行输出、权重与本地数据）。

> **权重校验与反序列化安全提示**：下载权重后请先执行 `(cd checkpoints && sha256sum -c SHA256SUMS.txt)` 或 `python scripts/check_release.py` 校验完整性；自定义 `.pt`（`torch.load(..., weights_only=False)`）与 `.pkl`（`pickle.load`）仅应加载可信且已校验来源的文件。

---

## 快速开始

查看内置参考靶点（仅需 CPU，不加载 PyTorch）：

```bash
python src/predict_v3.py --list_targets
```

准备包含 `name,vh,vl` 三列的 CSV（示例见 [examples/sample_antibodies.csv](examples/sample_antibodies.csv)），导出基础安装生成的环境路径：

```bash
export STAGE1_PY=/path/to/envs/abagscreen_s1/bin/python
export BOLTZ_BIN=/path/to/envs/abagscreen_boltz/bin/boltz
```

**1）基础安装 — 离线运行（零外传序列，无需安装 Chai-1）：**

```bash
# 离线单序列模式（写入 `msa: empty`），或通过 `--local_msa_dir /path/to/msas` 挂载本地预计算 MSA
bash scripts/run_pipeline.sh \
  --input examples/sample_antibodies.csv \
  --targets "EBV_gB EBV_gH_gL_gp42 EBV_gp350 CHIKV_E2_AB_trimer" \
  --out_dir runs/demo_offline --top_k 10 --gfp_decoy --single_sequence_msa
```

**2）可选远程 ColabFold MSA + 可选 Chai-1 v2 交叉复核（需先用 `WITH_CHAI1=1 bash scripts/setup_envs.sh` 安装）：**

```bash
export CHAI1_PY=/path/to/.venv_chai1/bin/python

bash scripts/run_pipeline.sh \
  --input examples/sample_antibodies.csv \
  --targets "EBV_gB EBV_gH_gL_gp42 EBV_gp350 CHIKV_E2_AB_trimer" \
  --out_dir runs/demo_dual --top_k 10 --gfp_decoy --with_chai1 --use_msa_server
```

**MSA 与来源校验说明**：`scripts/run_pipeline.sh` **默认关闭远程 MSA**，并在耗时计算前先检查 MSA 配置：离线运行需显式指定 `--local_msa_dir DIR`（按链匹配本地 `.csv`/`.a3m`）和/或 `--single_sequence_msa`（`msa: empty`）；联网调用 ColabFold MSA（`https://api.colabfold.com`）需显式附加 `--use_msa_server`。启动 Boltz-2 前会自动核对 `boltz_out/` 与本轮 `stage2_manifest.csv`，相同配置完整结果可直接续跑，配置或输入变更的旧目录自动隔离。`--custom_ag` 原文序列在包装脚本日志中会自动脱敏。附加 `--dry_run` 可仅打印待执行命令；已知结合抗体做表位定位时可附加 `--skip_stage1`。分步调用、`--score_ag_chains`、自定义抗原及少样本适配见 [examples/expected_workflow.md](examples/expected_workflow.md)。

---

## 常见场景参数建议

| 场景 | 推荐参数 | 主要参考指标 |
|---|---|---|
| 折叠结构域常规结合筛选 | 默认纯蛋白 Boltz-2（`3` recycles、`75` steps、`4` samples）+ `--emit_decoy_gfp`（离线传 `--local_msa_dir` / `--single_sequence_msa`） | `ab_ag_iptm_best`、`ab_ag_iptm_mean`、`best_pair_chains`、`b2_rank_mean_pae`、`n_ge_060`、`min_sym_pae_best` |
| 多链 / 伴侣复合物（如 `CHIKV E3-E2-E1`、`EBV gH/gL/gp42`） | 优先带完整生理复合物共折叠；传入 `--score_ag_chains`（如 `C,D`）另列目标链净界面分 | 全复合物 `ab_ag_iptm_*` + `best_pair_chains`；目标链 `target_ag_iptm_*`、`target_min_sym_pae_best`、`c1_target_iptm_*` |
| 中等规模免疫文库（100–500 株 BCR） | `--dedup_clonotypes`（`--clonotype_h3_id 0.85`）（测序有轻链 FR4 移码时可选加 `--repair_fr4`）聚类去重后跑 Stage 2 | `*_clonotypes.csv`、`clonotype_cluster_id`、`clonotype_size` |
| 同靶点少样本适配（`n_pos ≥ 5`） | `src/finetune_fewshot.py --save_best --strategy adaptive_dual_proto` → `--custom_probe_pkl`（校验 `target_seq_sha256`） | `adaptive_dual_proto`（`.pkl`）、`cv_oof_predictions.csv`、`active_rank_col_<target>` |
| 已知结合抗体的条件表位定位 | `--skip_stage1`（按需加 `--with_chai1` / `--add_nglycans`） | 预测 `.cif` 坐标文件（提取残基级 `<5 Å` 表位）+ CSV 接触汇总（`pose_jaccard`、`cdr_frac_best`、`n_polar_35_mean`、`salt_bridges_best`） |
| 双模型交叉复核 | 启用 `--with_chai1` | `fusion_status`、`dual_panel_rank_50_50`、`dual_raw_mean_50_50`、`agreement_flag` |
| 柔性多亚基复合物（如 `EBV_gH_gL_gp42`） | `--dual_template_mode`（包装脚本中可用 `--dual_template`） | 同时查看无模板与 apo 模板构象 |
| 高糖基化抗原表位定位（如 `EBV_gp350`） | `--add_nglycans` 和/或 `Chai-1 v2` | 3D `<5 Å` 接触表位（二分类排序请仍用纯蛋白模式） |
| 寡聚体冠部 / 跨亚基表位 | `CHIKV_E2_AB_trimer`、`EBV_gB_D34_trimer`、`EBV_gB_D1_trimer` | 合并检查对称链 `C/D/E` 接触 |
| 内在无序区（如 `EBV_EBNA1_1_120`） | Stage 1 截短无序区 + `--idr_window_scan`（`--rank_by idr_win_dual_bg_margin`） | `idr_best_win_*`、`idr_win_dual_bg_margin_*`、`bg_rel_margin_*`、`polyreactivity_flags`、`n_polar_35_mean` |

---

## 基准结果摘要

> **IgDesign 五面板开发集评估** · 在相同的 113 个验证名额下，序列与 Boltz-2 联合排序命中 **55** 个阳性，加入 ESMFold2 后命中 **61** 个（48.67% → 53.98%）。四个面板有增益，FXI 从 11/14 降至 8/14。ESMFold2 仅用于此次离线评估，尚未在独立队列验证。发布版默认设置不变。
>
> [查看逐面板结果与适用范围](docs/IGDESIGN_BENCHMARK_zh.md) · [下载七种方案的汇总表](results/tables/igdesign_reranking.csv)

完整实验记录、逐面板明细与 `v0.2.0`/`v0.2.1` 复核审计见 [docs/EXPERIMENT_LOGBOOK.md](docs/EXPERIMENT_LOGBOOK.md)、`results/tables/v3_default_hybrid_audit.json` 与 `results/tables/grand52_cluster_bootstrap_audit.json`。

- **Stage 1（`C3` 序列相似度控制：抗原 `<40%`、抗体 `<85%` 且节点度平衡；上游基础模型预训练语料不可完全核验）**：
  - 随机划分 AUROC 为 `0.7929`，`C3` 划分下为 `0.5767`（单链对照 `ab_only = ag_only = 0.5000`）。
  - **默认发布配置与历史配置分栏**（均在冻结 `TestC3 [n=1,166]` / `SAbC3 [n=402]` / `AbSci [n=469]` 上验证）：
    - `MultiSAAI-MC v3`（发布 3-seed，`v3_msmc_fam_full_seed*.pt`）：`TestC3 = 0.6202`、`SAbC3 = 0.6506`、`AbSci` 三子集 `0.5331 / 0.7150 / 0.3916`（均值 `0.5466`）。
    - `CDR-DualEncoder v3`（发布 5-seed，`v3_dual_cdr_exp_seed*.pt`）：`TestC3 = 0.5920`、`SAbC3 = 0.6568`、`AbSci` 三子集 `azgp1-a (n=95) = 0.4167`、`chi3l2 (n=187, MMseqs2 无命中) = 0.9308`、`il36ra (n=187, 训练集可见抗原) = 0.8588`（三子集均值 `0.7354`）。
    - **当前默认发布混合（`0.45 / 0.55`：`v3_msmc_fam_full + v3_dual_cdr_exp`，见 `v3_default_hybrid_audit.json`）**：`ValC3 = 0.6148`、**`TestC3 = 0.6075`**、**`SAbC3 = 0.6596`**、`AbSci` 三子集 `0.4769 / 0.8698 / 0.8439`（均值 `0.7302`）。
    - 历史归档混合（`v3_results.json`，使用无 `_exp` 分支 `v3_dual_paired_igb_cdr`）：`ValC3 = 0.6158`、`TestC3 = 0.6035`、`SAbC3 = 0.6568`、`AbSci` 均值 `0.7204`。两套混合在 `TestC3` 上均未优于单模型 `MultiSAAI-MC v3`。
  - **零样本 Stage 1 固定名额召回核查（`C1_24`，跨病毒错配硬负）**：在历史 24 条记录（`results/tables/stage1_vs_stage2_24panel.csv`，12 正 / 12 跨病毒错配阴性）上按各靶点 `v3_hybrid_prob` 保留前 50% 名额（共 12 个名额），保留了 **7/12 条阳性（召回率 `58.3%`：`EBV_gB` 2/4、`EBV_gHgL` 1/3、`CHIKV_E2E1` 2/3、`EBV_EBNA1` 2/2 [仅 2 正 2 人工负]）**，对应分层随机期望为 `6.0/12`（明细见 `grand52_cluster_bootstrap_audit.json` 的 `stage1_budgeted_recall_c1_24`）。因此中小规模折叠域文库不宜用零样本 Stage 1 做大幅截断，建议直接 `--skip_stage1`（配合 `--dedup_clonotypes`），或在积累 `n_pos ≥ 5` 湿实验数据后使用少样本探针。
  - 在 230 个未见结构上，已测序列模型对同抗原匹配与错配抗体的表位区分差值 `Δ ≈ 0.000`。
  - **少样本探针与二阶段统一共识（`v0.2.3+`）**：`src/finetune_fewshot.py` 提供 `adaptive_dual_proto`（`src/abagscreen/fewshot_probes.py`），在零新增基础模型依赖前提下，用样本量平滑收缩（`w_disc = n_pos / (n_pos + 20)`）在对数几率空间融合“方差下界双视角线性探针（`Full-9216 + CDR-4608`）”与“去均值多表位平滑余弦原型（`SafeLSEProto`）”。相对 `Full-Std`，12 个多克隆型队列的平均 AUROC 从 **`0.6697` 升至 `0.7121`**（`AUPRC 0.719 -> 0.742`，配对 Wilcoxon `p = 0.0212`；相对 `CLI Auto` `0.6352` 为 `p = 0.0005`），所评估的 13 个队列中最大单队列降幅为 **`0.013`**（公开逐队列与匿名外部汇总见 [results/tables/fewshot_13cohort_summary.csv](results/tables/fewshot_13cohort_summary.csv) 及 [docs/EXPERIMENT_LOGBOOK.md](docs/EXPERIMENT_LOGBOOK.md#L225-L238)）。导出探针记录 `target_seq_sha256`，防止同名 `custom_ag` 探针误覆写不同目标的排序。另提供可选 `--repair_fr4` 轻链 J–C 1-bp 移码修复（完整序列零改动）；Stage 2 同步提供 `b2_rank_mean_pae`、`dual_raw_mean_50_50`、`best_pair_chains` 与可选 `--score_ag_chains` 目标链指标。
  - **Stage 1 推理增强（`v0.2.2`）**：默认附带 0 算力 CDR 理化特征与多反应性提示列（`polyreactivity_flags`，仅告警不淘汰），以及基于内置跨家族无关背景面板的去偏边际 `bg_rel_margin_*`（单靶点亦可计算，可用 `--no_bg_margin` 关闭）。由于背景扣减在不同靶点上存在取舍（如 `AbBD/1n8z 0.681 -> 0.903`、`AbSci/azgp1-a 0.480 -> 0.560`，但 `AbSci/chi3l2 0.870 -> 0.757`、`SAbC3 0.659 -> 0.629`），默认仍保持按 `hybrid_*` 排序；需要去偏或无序区滑窗扫描时可通过 `--rank_by bg_rel_margin` 或 `--idr_window_scan` 显式启用。
- **Stage 2（`GRAND_52`：52 组复合物，7 个面板各自正负平衡；26 个唯一 `ab_key` 簇分布为 `7` 个 1正0负、`14` 个 1正1负 [全在 `NEW_28`]、`3` 个 1正2负、`2` 个 1正3负；区间与 `p` 值采用按 `ab_key` 整簇 10,000× 配对 Bootstrap，排名与 8 位舍入规则由 `predict_v3.panel_rank_blend_50_50` 统一实现）**：
  - `NEW_28`（独立队列，14 抗体簇）：Boltz-2 原始 `0.7449`（面板秩 `0.7296`）、Chai-1 `0.5510`、50/50 面板秩融合 `0.6990` `[0.490, 0.916]`（相对 B2 原始 `Δ = -0.0459, p = 0.740`）。
  - `GRAND_52`（全部 7 面板，26 抗体簇）：Boltz-2 原始 `0.6509`、**Boltz-2 单模型面板秩 `0.6598` `[0.524, 0.797]`**、Chai-1 `0.5680`、双模型面板秩融合 **`0.6820` `[0.551, 0.811]`**（相对 B2 原始 `Δ = +0.0311 [-0.140, +0.202], p = 0.695`；**相对同口径 B2 单模型面板秩 `Δ = +0.0222 [-0.099, +0.155], p = 0.756`**；现有证据不足以将双模型设为必选）。
  - **截断后未见样本（同时报告按行排除与按 `ab_key` 整簇排除两种口径）**：
    - `GRAND_POST_45`（按行排除早期记录，24 抗体簇）：Boltz-2 `0.6842`、Chai-1 `0.6518`、固定全表秩融合 `0.7206` `[0.582, 0.861]`（子集内重排 `0.7136 [0.572, 0.858], p = 0.680`）；按 `ab_key` 整簇排除早期抗体后为 **`GRAND_POST_40_AB_EXCL`**（40 行、19 正 / 21 负、19 抗体、0 残留早期抗体）：Boltz-2 `0.6692`、Chai-1 `0.6642`、子集重排融合 `0.7105` `[0.571, 0.853]`（固定秩 `0.7243`）。
    - `NEW_POST_23`（按行排除早期记录，仍保留 5 个早期抗体的阴性行，14 抗体簇）：Boltz-2 `0.7460`、Chai-1 `0.6587`、融合 `0.7738` `[0.559, 1.000]`；按 `ab_key` 整簇排除后为 **`NEW_POST_18_AB_EXCL`**（18 行、9 正 / 9 负、9 抗体、0 残留早期抗体）：Boltz-2 `0.6914`、Chai-1 `0.7284`、子集重排融合 `0.7901` `[0.580, 0.994]`（固定秩 `0.8086`），单模型先后反转反映小样本组成敏感性。
- **3D `<5 Å` 表位恢复（19 个 PDB 阳性，其中截断后 2024–2026 为 12 个；纯蛋白模式，基于预测 `.cif` 坐标计算）**：
  - **单模型首选 Top-1（`F1 ≥ 0.40`）**：Boltz-2 `3/19 (15.8%)`（截断后 `2/12`），Chai-1 `4/19 (21.1%)`（截断后 `3/12`）；`F1 ≥ 0.30` 下分别为 `4/19`（`3/12`）与 `8/19`（`5/12`）。
  - **双模型各给一个首选时任一命中（Top-1 并集，查看 2 个构象）**：`F1 ≥ 0.40` 为 `6/19 (31.6%)`（截断后 `4/12 = 33.3%`）；`F1 ≥ 0.30` 为 `10/19 (52.6%)`（截断后 `6/12 = 50.0%`）。
  - **事后从 4 采样中选择最佳的上限（Oracle-4，`F1 ≥ 0.40`）**：Boltz-2 `6/19 (31.6%)`、Chai-1 `8/19 (42.1%)`、双模型并集 `12/19 (63.2%)`（截断后 `8/12 = 66.7%`）；叠加 apo 模板与三聚体多条件上限覆盖 `15/19 (78.9%)`。Oracle 仅反映构象生成上限，不等同于盲选 Top-1 准确率。
  - **输出粒度说明**：常规 Stage-2 CSV（`boltz2_scores.csv`、`chai1_scores.csv`）提供**接触汇总指标**（`cdr_frac_best`、`n_polar_35_mean`、`salt_bridges_best`、`gly_hit_55A_best`、`gly_hit_85A_best`、`pose_jaccard`），不直接输出残基级列表；残基级 `<5 Å` 表位清单需从保存的 `.cif` 坐标文件提取。

---

## 已知局限与负结果

- **GFP 诱饵**：直接做 `1.0 × GFP` 扣分在正常抗体上反而拉低排序（`NEW_POST_23: 0.746 -> 0.627`，行级抽样 `p = 0.042`），默认仍按 `ab_ag_iptm_best` 排序，GFP 仅作多样本黏性告警（`HIGH_STICKY`）。
- **BSA（`3V03`）诱饵**：与 GFP 无正相关（`r = -0.147`）且在 C1/C2 均拉低 AUROC，已弃用。
- **共价 N-糖基（`--add_nglycans`）**：能改善 `EBV_gp350` 表位定位（`3/4` 恢复），但会拉低二分类排序 AUROC（`gp350: 0.680 -> 0.480`、`gH/gL: 0.889 -> 0.667`）。
- **辅助界面物理指标**：盐桥与糖基冲突回避在无模板 Boltz-2 上有提升，但在三聚体和 Chai-1 坐标上未能复现；`dSASA`、原子碰撞与疏水比例在 `NEW_28` 上失效，仅作辅助列输出。
- **无序区与短肽**：Boltz-2 `ipTM` 在内在无序区失效、在裸 20-mer 短肽上易饱和（`0.89–0.97`）。
- **启发式 CDR 注释**：`features.py` 为与 Stage-1 训练特征保持一致采用锚点正则近似（可通过 `annotate_cdr_approx_with_meta` 获取 fallback 诊断），如需严格 IMGT/Chothia 编号建议另行调用 ANARCI。
- **实验性少样本微调（`src/finetune_fewshot.py`）**：仅执行严格末端头 L2-SP 微调（`ab_net.6 + scale + bias`，不含历史样本回放）或冻结特征 L2 线性探针；导出神经权重建议配合独立通用验证集 `--val_csv`（勿传入最终 `TestC3`）与 `--max_forgetting` / `--require_forgetting_guard`。

---

## 测试与协议

```bash
pytest -v -rs
python scripts/check_release.py --allow-missing-checkpoints
```

仓库代码采用 [MIT 协议](LICENSE)。使用本流程时请同时遵守上游模型与数据集协议（ESM-2 MIT、IgBert MIT、Boltz-2 MIT、Chai-1 Apache-2.0 及 SAbDab / AbSci / AbBD / UniProt / RCSB PDB）。本工具用于候选抗体优先级排序与结构假说生成，实际阈值需结合湿实验（ELISA / SPR / BLI）校准。
