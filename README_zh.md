# AbAgScreen

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/shiningleeeee/AbAgScreen/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md)

**AbAgScreen** 是一套结合序列初筛与 3D 结构共折叠的抗体–抗原筛选和表位定位流程。Stage 1 使用配对 `IgBert` 与 `ESM-2 650M` 进行快速序列排序，Stage 2 调用 `Boltz-2.2.1`（可选搭配 `Chai-1 v2`）进行复合物共折叠与界面评估。仓库内置了 EBV（`gB`、`gH/gL[/gp42]`、`gp42`、`gp350`、`EBNA1`）和 CHIKV（`E3-E2-E1`）的参考抗原序列及无抗体 apo 模板，也可通过 `--custom_ag` 输入任意单链或多链抗原。

如果输入抗体已经过实验确认结合、目标是**条件表位定位**而非结合二分类，可通过 `--skip_stage1` 直接跳过一阶段进入结构预测。

---

## 流程概览

1. **Stage 1（序列初筛，可通过 `--skip_stage1` 跳过）**：使用 `Exscientia/IgBert`（配对重轻链输入）与 `facebook/esm2_t33_650M_UR50D` 提取表征，结合 `MultiSAAI-MC v3` 和 `CDR-DualEncoder v3` 集成打分。同时评估两个及以上靶点时，自动输出跨靶点相对边际（`rel_margin_<target>`）以提示整体基线偏高的抗体。
2. **Stage 2a（Boltz-2.2.1 共折叠）**：生成 Boltz-2 输入 YAML 与任务清单 `stage2_manifest.csv`，支持同源多聚体共享实体（`id: [C, D, E]`）、无抗体 apo 模板、GFP（`1EMA`）黏性诱饵以及在 `N-X-S/T` 位点附加共价 `NAG` 糖基。解析脚本仅在经 `.cif` 验证的蛋白链之间计算 `Ab <-> Ag` 跨界面 `ipTM` 与对称 `PAE`；若字段缺失、链映射异常或结构解析失败，则显式标为 `NaN` 并记录 `parse_status` / `parse_error`，不静默回退到全局 `iptm`（全局值单独存于 `global_iptm_best`）。
3. **Stage 2b（可选 Chai-1 v2 与双模型融合）**：直接将 Boltz-2 生成的 `.csv` MSA 转换为 `.aligned.pqt` 复用，超过 `1,024 aa` 或 OOM 时自动启用逐模块 CPU 卸载；融合采用外连接并校验主键唯一性，显式区分 `BOTH_OK`、`B2_ONLY`、`C1_ONLY`、`BOTH_FAILED`，严格双模型融合列仅在 `BOTH_OK` 样本上计算，单模型回退秩单列于 `fallback_rank_score` / `score_source`。

---

## 安装与权重下载

### 1. 克隆仓库并下载 Stage-1 权重

```bash
git clone https://github.com/shiningleeeee/AbAgScreen.git
cd AbAgScreen

# 从 GitHub Releases 下载 Stage-1 权重（13 个 .pt 文件，约 152 MB）
gh release download v0.1.0 -p abagscreen-checkpoints-v3.tar.gz
tar -xzf abagscreen-checkpoints-v3.tar.gz && rm abagscreen-checkpoints-v3.tar.gz
cd checkpoints && sha256sum -c SHA256SUMS.txt && cd ..
```

### 2. 配置隔离环境

Stage 1（Python 3.12）与 Stage 2（Python 3.11）采用独立环境以避免依赖冲突：

```bash
bash scripts/setup_envs.sh              # 安装 Stage 1 与 Boltz-2.2.1
WITH_CHAI1=1 bash scripts/setup_envs.sh # 额外创建 Chai-1 v2 独立虚拟环境
```

上游公开权重（`facebook/esm2_t33_650M_UR50D`、`Exscientia/IgBert`、`Boltz-2` 及可选 `Chai-1 v2`）会在首次推理时自动下载。如需容器部署，可使用 [Dockerfile](Dockerfile)。

---

## 快速开始

查看内置参考靶点（仅需 CPU，不加载 PyTorch）：

```bash
python src/predict_v3.py --list_targets
```

准备包含 `name,vh,vl` 三列的 CSV（示例见 [examples/sample_antibodies.csv](examples/sample_antibodies.csv)），运行完整流程：

```bash
export STAGE1_PY=/path/to/envs/abagscreen_s1/bin/python
export BOLTZ_BIN=/path/to/envs/abagscreen_boltz/bin/boltz
export CHAI1_PY=/path/to/.venv_chai1/bin/python   # 仅在使用 --with_chai1 时需要

bash scripts/run_pipeline.sh \
  --input examples/sample_antibodies.csv \
  --targets "EBV_gB EBV_gH_gL_gp42 EBV_gp350 CHIKV_E2_AB_trimer" \
  --out_dir runs/demo --top_k 10 --gfp_decoy --with_chai1
```

附加 `--dry_run` 可仅打印待执行命令；已知结合抗体做表位定位时可附加 `--skip_stage1`。分步调用、自定义抗原（`--custom_ag`）及实验性少样本微调（`src/finetune_fewshot.py` → `--custom_dual_dir` / `--custom_probe_pkl`）见 [examples/expected_workflow.md](examples/expected_workflow.md)。

---

## 常见场景参数建议

| 场景 | 推荐参数 | 主要参考指标 |
|---|---|---|
| 折叠结构域常规结合筛选 | 默认纯蛋白 Boltz-2 + `--emit_decoy_gfp` | `ab_ag_iptm_best`、`ab_ag_iptm_mean`、`n_ge_060`、`min_sym_pae_best` |
| 已知结合抗体的条件表位定位 | `--skip_stage1`（按需加 `--with_chai1` / `--add_nglycans`） | 3D `<5 Å` 接触表位、`pose_jaccard`、`cdr_frac_best` |
| 双模型交叉复核 | 启用 `--with_chai1` | `fusion_status`、`dual_panel_rank_50_50`、`agreement_flag` |
| 柔性多亚基复合物（如 `EBV_gH_gL_gp42`） | `--dual_template_mode`（包装脚本中可用 `--dual_template`） | 同时查看无模板与 apo 模板构象 |
| 高糖基化抗原表位定位（如 `EBV_gp350`） | `--add_nglycans` 和/或 `Chai-1 v2` | 3D `<5 Å` 接触表位（二分类排序请仍用纯蛋白模式） |
| 寡聚体冠部 / 跨亚基表位 | `CHIKV_E2_AB_trimer`、`EBV_gB_D34_trimer`、`EBV_gB_D1_trimer` | 合并检查对称链 `C/D/E` 接触 |
| 内在无序区（如 `EBV_EBNA1_1_120`） | Stage 1 匹配实际截短构建 | `hybrid_*`、`rel_margin_*`、`n_polar_35_mean` |

---

## 基准结果摘要

完整实验记录、逐面板明细与 `v0.2.0` 聚类 Bootstrap 复核见 [docs/EXPERIMENT_LOGBOOK.md](docs/EXPERIMENT_LOGBOOK.md) 与 `results/tables/grand52_cluster_bootstrap_audit.json`。

- **Stage 1（`C3` 序列相似度控制：抗原 `<40%`、抗体 `<85%` 且节点度平衡；上游基础模型预训练语料不可完全核验）**：
  - 随机划分 AUROC 为 `0.7929`，`C3` 划分下为 `0.5767`（单链对照 `ab_only = ag_only = 0.5000`）。
  - `MultiSAAI-MC v3` 在 `TestC3` 为 `0.6202`（`SAbC3 = 0.6505`）；`CDR-DualEncoder v3` 在 `SAbC3` 为 `0.6568`（外部 `AbSci chi3l2 = 0.9308`）；混合集成 `v3_hybrid (0.45 / 0.55)` 为 `TestC3 = 0.6035`、`SAbC3 = 0.6568`（在 `TestC3` 上未优于最优单模型）。
  - 在 230 个未见结构上，已测序列模型对同抗原匹配与错配抗体的表位区分差值 `Δ ≈ 0.000`。
- **Stage 2（`GRAND_52`：52 组复合物 / 26 株独特抗体，以下区间与 `p` 值采用按抗体 `ab_key` 聚类的 10,000× 配对 Bootstrap）**：
  - `NEW_28`（独立队列，14 抗体簇）：Boltz-2 `0.7449`、Chai-1 `0.5510`、50/50 面板秩融合 `0.6990` `[0.490, 0.916]`（`Δ = -0.0459, p = 0.740`）。
  - `GRAND_52`（全部 7 面板，26 抗体簇）：Boltz-2 `0.6509`、Chai-1 `0.5680`、双模型融合 `0.6820` `[0.551, 0.811]`（`Δ = +0.0311, p = 0.695`）。
  - `GRAND_POST_45`（24 抗体簇）：Boltz-2 `0.6842`、Chai-1 `0.6518`、双模型融合 `0.7206` `[0.582, 0.861]`（`p = 0.633`）；`NEW_POST_23`（14 抗体簇）融合为 `0.7738` `[0.559, 1.000]`（`p = 0.909`）。小样本下双模型相对单模型的差值均未达统计显著。
- **3D `<5 Å` 表位恢复（19 个 PDB 阳性，其中截断后 2024–2026 为 12 个；纯蛋白模式）**：
  - **Top-1（盲选首位模型）**：`F1 ≥ 0.40` 下 Boltz-2 为 `3/19 (15.8%)`，Chai-1 为 `4/19 (21.1%)`，两者并集 `6/19 (31.6%)`（截断后 `4/12 = 33.3%`）；`F1 ≥ 0.30` 下分别为 `4/19`、`8/19`、并集 `10/19 (52.6%)`（截断后 `6/12 = 50.0%`）。
  - **Oracle-4（4 采样候选生成上限，`F1 ≥ 0.40`）**：Boltz-2 `6/19 (31.6%)`、Chai-1 `8/19 (42.1%)`、双模型并集 `12/19 (63.2%)`（截断后 `8/12 = 66.7%`）；叠加 apo 模板与三聚体构象后多条件 oracle 覆盖 `15/19 (78.9%)`。Oracle 反映候选构象生成上限，不能等同于盲选 Top-1 准确率。

---

## 已知局限与负结果

- **GFP 诱饵**：直接做 `1.0 × GFP` 扣分在正常抗体上反而拉低排序（`NEW_POST_23: 0.746 -> 0.627, p = 0.042`），默认仍按 `ab_ag_iptm_best` 排序，GFP 仅作多样本黏性告警（`HIGH_STICKY`）。
- **BSA（`3V03`）诱饵**：与 GFP 无正相关（`r = -0.147`）且在 C1/C2 均拉低 AUROC，已弃用。
- **共价 N-糖基（`--add_nglycans`）**：能改善 `EBV_gp350` 表位定位（`3/4` 恢复），但会拉低二分类排序 AUROC（`gp350: 0.680 -> 0.480`、`gH/gL: 0.889 -> 0.667`）。
- **辅助界面物理指标**：盐桥与糖基冲突回避在无模板 Boltz-2 上有提升，但在三聚体和 Chai-1 坐标上未能复现；`dSASA`、原子碰撞与疏水比例在 `NEW_28` 上失效，仅作辅助列输出。
- **无序区与短肽**：Boltz-2 `ipTM` 在内在无序区失效、在裸 20-mer 短肽上易饱和（`0.89–0.97`）。
- **启发式 CDR 注释**：`features.py` 为与 Stage-1 训练特征保持一致采用锚点正则近似（可通过 `annotate_cdr_approx_with_meta` 获取 fallback 诊断），如需严格 IMGT/Chothia 编号建议另行调用 ANARCI。
- **实验性少样本微调（`src/finetune_fewshot.py`）**：仅执行严格末端头 L2-SP 微调（`ab_net.6 + scale + bias`，不含历史样本回放）或冻结特征 L2 线性探针；导出神经权重建议配合独立通用验证集 `--val_csv`（勿传入最终 `TestC3`）与 `--max_forgetting` / `--require_forgetting_guard`。

---

## 测试与协议

```bash
pytest -v
python scripts/check_release.py --allow-missing-checkpoints
```

仓库代码采用 [MIT 协议](LICENSE)。使用本流程时请同时遵守上游模型与数据集协议（ESM-2 MIT、IgBert Apache-2.0、Boltz-2 MIT、Chai-1 Apache-2.0 及 SAbDab / AbSci / AbBD / UniProt / RCSB PDB）。本工具用于候选抗体优先级排序与结构假说生成，实际阈值需结合湿实验（ELISA / SPR / BLI）校准。
