# AbAgScreen

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/shiningleeeee/AbAgScreen/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md)

**AbAgScreen** 是一套结合序列初筛与 3D 结构共折叠的抗体–抗原筛选和表位定位流程。Stage 1 使用配对 `IgBert` 与 `ESM-2 650M` 对候选抗体进行快速排序，Stage 2 调用 `Boltz-2.2.1`（并可选搭配 `Chai-1 v2`）进行复合物共折叠与界面评估。仓库内置了 EBV（`gB`、`gH/gL[/gp42]`、`gp42`、`gp350`、`EBNA1`）和 CHIKV（`E3-E2-E1`）的参考抗原序列及无抗体 apo 模板，也可通过 `--custom_ag` 输入任意单链或多链抗原。

---

## 流程概览

1. **Stage 1（序列初筛）**：使用 `Exscientia/IgBert`（配对重轻链输入）与 `facebook/esm2_t33_650M_UR50D` 提取表征，结合 `MultiSAAI-MC v3` 和 `CDR-DualEncoder v3` 集成打分。同时评估两个及以上靶点时，会自动计算跨靶点相对边际（`rel_margin_<target>`），用于提示在所有靶点上整体虚高的抗体。
2. **Stage 2a（Boltz-2.2.1 共折叠）**：自动生成 Boltz-2 输入 YAML，支持同源多聚体共享实体（`id: [C, D, E]`）、无抗体 apo 模板、GFP（`1EMA`）黏性诱饵以及在 `N-X-S/T` 位点附加共价 `NAG` 糖基。解析脚本仅在蛋白链之间计算 `Ab <-> Ag` 跨界面 `ipTM` 与对称 `PAE`，避免受到 `VH-VL` 内部或配体链的干扰。
3. **Stage 2b（可选 Chai-1 v2 与双模型融合）**：将 Boltz-2 生成的 `.csv` MSA 直接转换为 Chai-1 所需的 `.aligned.pqt` 以复用检索结果，并在显存紧张或序列超过 `1,024 aa` 时自动切换模块 CPU 卸载；随后对 Boltz-2 和 Chai-1 进行面板内 50/50 秩融合。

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

上游公开模型权重（`facebook/esm2_t33_650M_UR50D`、`Exscientia/IgBert`、`Boltz-2` 及可选的 `Chai-1 v2`）会在首次推理时自动下载。如需容器部署，可直接使用 [Dockerfile](Dockerfile)。

---

## 快速开始

查看内置参考靶点（仅需 CPU，不加载 PyTorch）：

```bash
python src/predict_v3.py --list_targets
```

准备包含 `name,vh,vl` 三列的 CSV（示例见 [examples/sample_antibodies.csv](examples/sample_antibodies.csv)，含 4 条公开 PDB 抗体），运行完整流程：

```bash
export STAGE1_PY=/path/to/envs/abagscreen_s1/bin/python
export BOLTZ_BIN=/path/to/envs/abagscreen_boltz/bin/boltz
export CHAI1_PY=/path/to/.venv_chai1/bin/python   # 仅在使用 --with_chai1 时需要

bash scripts/run_pipeline.sh \
  --input examples/sample_antibodies.csv \
  --targets "EBV_gB EBV_gH_gL_gp42 EBV_gp350 CHIKV_E2_AB_trimer" \
  --out_dir runs/demo --top_k 10 --gfp_decoy --with_chai1
```

附加 `--dry_run` 可仅打印待执行命令。分步手动调用方式及自定义抗原参数（`--custom_ag "CHAIN1|CHAIN2"`）见 [examples/expected_workflow.md](examples/expected_workflow.md)；积累一定湿实验数据后，可通过 `python src/finetune_fewshot.py --help` 进行按克隆型分组的少样本校准。

---

## 常见场景参数建议

| 场景 | 推荐参数 | 主要参考指标 |
|---|---|---|
| 折叠结构域常规结合筛选 | 默认纯蛋白 Boltz-2 + `--emit_decoy_gfp` | `ab_ag_iptm_best`、`ab_ag_iptm_mean`、`n_ge_060`、`min_sym_pae_best` |
| 双模型交叉复核 / 提高表位覆盖 | 启用 `--with_chai1` | `dual_panel_rank_50_50`、`agreement_flag` |
| 柔性多亚基复合物（如 `EBV_gH_gL_gp42`） | `--dual_template_mode`（脚本包装器中为 `--dual_template`） | 同时查看无模板与 apo 模板构象 |
| 高糖基化抗原表位定位（如 `EBV_gp350`） | `--add_nglycans` 和/或 `Chai-1 v2` | 3D `<5 Å` 接触表位（二分类排序请仍用纯蛋白模式） |
| 寡聚体冠部 / 跨亚基表位 | `CHIKV_E2_AB_trimer`、`EBV_gB_D34_trimer`、`EBV_gB_D1_trimer` | 合并检查对称链 `C/D/E` 接触 |
| 内在无序区（如 `EBV_EBNA1_1_120`） | Stage 1 匹配实际截短构建 | `hybrid_*`、`rel_margin_*`、`n_polar_35_mean` |

---

## 基准结果摘要

完整实验设计、逐靶点数据及 12 张矢量基准图见 [docs/EXPERIMENT_LOGBOOK.md](docs/EXPERIMENT_LOGBOOK.md) 与 `results/figures/`。

- **Stage 1（严格 `C3`：抗原 `<40%`、抗体 `<85%` 相似度且节点度平衡）**：
  - 随机划分 AUROC 为 `0.7929`，严格 `C3` 下为 `0.5767`（单链对照 `ab_only = ag_only = 0.5000`）。
  - `MultiSAAI-MC v3` 在 `TestC3` 达到 `0.6202`（`SAbC3 = 0.6505`）；`CDR-DualEncoder v3` 在 `SAbC3` 达到 `0.6568`（外部零同源 `AbSci chi3l2 = 0.9308`）；混合集成 `v3_hybrid (0.45 / 0.55)` 为 `TestC3 = 0.6035`、`SAbC3 = 0.6568`。
  - 在 230 个未见结构上，纯序列模型对同抗原匹配抗体与错配抗体的表位区分差值 `Δ ≈ 0.000`，说明表位定位需依赖 Stage-2 结构共折叠。
- **Stage 2（`GRAND_52` 独立平衡基准：52 组复合物，26 阳性 / 26 阴性，同源 MSA 复用）**：
  - `NEW_28`（独立队列，0 抗体交集）：Boltz-2 `0.7449`、Chai-1 `0.5510`、50/50 面板秩融合 `0.6964` `[0.462, 0.900]`。
  - `GRAND_52`（全部 7 个面板）：Boltz-2 `0.6509`、Chai-1 `0.5680`、双模型融合 `0.6812` `[0.522, 0.824]`（`p = 0.690`）。
  - `GRAND_POST_45`（截断日期后结构 + 非 PDB 抗体）：Boltz-2 `0.6842`、Chai-1 `0.6518`、双模型融合 `0.7206` `[0.549, 0.875]`；`NEW_POST_23` 融合达到 `0.7738`（全局秩 `0.8095`）。小样本下双模型相较 Boltz-2 的差值尚未达到统计显著（`p ≥ 0.30`）。
  - **3D `<5 Å` 表位定位互补性（19 个 PDB 阳性，纯蛋白模式，`oracle-4 F1 ≥ 0.40`）**：Boltz-2 为 `6/19 (31.6%)`，Chai-1 为 `8/19 (42.1%)`，双模型并集达 `12/19 (63.2%)`（2024–2026 截断后样本为 `8/11 = 72.7%`）；叠加 apo 模板与三聚体构象后合计 `15/19 (78.9%)`。

---

## 已知局限与负结果

- **GFP 诱饵**：直接做 `1.0 × GFP` 扣分在正常非黏性抗体上反而降低排序表现（`NEW_POST_23` 由 `0.746` 降至 `0.627`，`p = 0.042`），因此默认仍按 `ab_ag_iptm_best` 排序，GFP 仅用于多样本极端黏性告警（`HIGH_STICKY`）。
- **BSA（`3V03`）诱饵**：与 GFP 黏性无正相关（`r = -0.147`）且在 C1/C2 均拉低 AUROC，已弃用。
- **共价 N-糖基（`--add_nglycans`）**：在 `EBV_gp350` 上能显著改善 3D 表位定位（`3/4` 恢复，含 2025 `9pf9`），但会拉低二分类排序 AUROC（`gp350: 0.680 -> 0.480`，`gH/gL: 0.889 -> 0.667`），建议仅用于高糖基化抗原的表位定位。
- **辅助物理界面指标**：盐桥数与糖基冲突回避在无模板 Boltz-2 上有提升，但在三聚体模式及 Chai-1 坐标上未能复现；`dSASA`、原子碰撞数和疏水比例在独立集 `NEW_28` 上失效，仅作辅助列输出。
- **无序区与短肽**：Boltz-2 `ipTM` 在内在无序区（如 `EBNA1 1–120`）失效，在裸露 20-mer 短肽上容易饱和（`0.89–0.97`），应尽量使用与实验一致的构建长度。
- **小样本微调**：仅用单靶点样本直接微调会导致通用性能下降（`TestC3 -0.0341`），建议阳性样本 `< 5` 时优先保持零样本权重。

---

## 测试与协议

```bash
pytest -v
python scripts/check_release.py --allow-missing-checkpoints
```

仓库代码采用 [MIT 协议](LICENSE)。使用本流程时请同时遵守上游模型与数据集协议（ESM-2 MIT、IgBert Apache-2.0、Boltz-2 MIT、Chai-1 Apache-2.0 及 SAbDab / AbSci / AbBD / UniProt / RCSB PDB）。本工具用于候选抗体优先级排序与结构假说生成，实际阈值需结合具体湿实验（ELISA / SPR / BLI）校准。
