# Retrieval-Augmented Multimodal Reranking

**中文** | [English](README_EN.md)

Paper | Interactive Demo (Coming Soon) | [Models](https://github.com/daniel-guooo/mm-retrieval-rerank/releases/tag/microlens-artifacts-20261204)

## V3

V3 参照抖音、快手、YouTube 的多级漏斗重写了整条链路：行为对齐的多模态物品表示和语义 ID，全量 softmax 训练的序列用户模型，六路召回与配额合并，从精排蒸馏的粗排，目标注意力 + RankMixer 精排，以及 MMR 和探索位的列表规则，任何一级失败都会退回下一级（最后退回 V2）。冻结后在测试集上只评了一次：V3 主线 HR@10 13.46%、NDCG@10 0.08096，V2 冻结版为 11.64%、0.07199（HR@10 +1.82 个点 [+1.10, +2.50]，NDCG@10 +0.0090 [+0.0050, +0.0128]），三个种子在验证集和测试集上都显著；在用户笔记本上单线程端到端 P95 41.7 ms，同机交替测量的 V2 冻结版为 44.2 ms：在 50 ms 上限内，但高于 35 ms 的设计目标，精排和召回都超出各自的分阶段预算。代价是推荐更集中：验证集前十覆盖率 37.8%，V2 为 44.2%。

[V3 最终报告](reports/v3/final.md) · [V1–V3 设计讲解](docs/design_v1_v2_v3.md) · [设计文档](https://claude.ai/artifact/9uvbddZkqTkRSWWM5xYXR7) · [冻结记录](reports/v3/frozen_v3.json) · [服务与降级链](docs/v3_serving.md) · [排行榜](reports/v3/leaderboard.csv)

## V2 冻结版

V2 使用 CLIP、共现和顺序转移召回 Top‑400，再用带双塔特征的 DIN 排序。在 5,000 名官方测试用户上，冻结配置的 **HR@10 为 11.64%，NDCG@10 为 0.07199**。四路召回、离线 Qwen 封面特征和近重复抑制均有独立对照。

从数据准备、训练和固定候选评估到单请求演示，都可以从复现索引开始。索引里有实验配置、模型 SHA‑256 和结果路径。[V2 复现索引](docs/v2_experiment_index.md) · [官方测试报告](reports/retrieval/v2-e4-validation.md) · [运行手册](docs/v2_serving.md)

V2.1 在固定 Top‑400 预算下研究如何分配双塔独家候选名额，并用匹配的五折训练和两个种子复核。[V2.1 配额验证](reports/retrieval/v2-quota-validation.md)

## V1 课程实验

CMU 18-794 课程项目。在 HaNoRec 发布的 MicroLens 子集上，用冻结的 CLIP 从全库召回候选，再用 Qwen2.5-VL-3B-Instruct 对候选逐个打分，预测用户下一次观看的短视频。项目比较全库随机负例和召回负例，并在同一套候选上评估 SFT、DPO 和 HaNoRec 改法。

<p align="center">
  <img src="reports/figures/pipeline_overview.jpg" alt="系统流程：冻结 CLIP 召回、Qwen2.5-VL 逐候选重排与重排器训练" width="100%">
</p>
<p align="center"><b>图 1.</b> 系统流程。(a) 冻结的 CLIP 编码器融合标题和图像向量，按 0.75 × 最佳历史匹配 + 0.25 × 最近一次匹配召回 Top-100 候选，并排除历史物品。(b) Qwen2.5-VL-3B 读取有序历史标题和单个候选的标题与图像，以 <code>log P(Yes) − log P(No)</code> 排序。(c) 仅训练阶段：用随机或召回负例做 LoRA SFT，再做 DPO 或 HaNoRec 式训练。</p>

## 方法

1. **全库召回。** 缓存 19,220 个物品的 CLIP ViT-B/32 标题和图像向量。对每个候选，用其与历史物品的最大相似度和最近一次交互的相似度按 0.75 / 0.25 加权。主实验使用固定的自然 Top-100 候选。
2. **逐候选重排。** Qwen 输入最近最多五个历史标题，以及一个候选的标题和图像，用 `log P(Yes) − log P(No)` 排序。正式训练固定 18,000 位训练用户，每人构造 1 正 4 负。两组负例都排除用户在训练序列中的全部已观测物品。召回组从原始 Top-50 中采样。
3. **训练对照。** 两组 SFT 各从 Qwen 基础模型出发。每个种子的两组 DPO 和两组 HaNoRec 共用该种子的 SFT random adapter 作为初始化和冻结参考。HaNoRec 增加基于全库近邻分布的 HaRS 和 LoRA 噪声正则 NoDO。

## 已核验的验证结果

以下来自 **5,000 名验证用户**，固定候选召回了 **499 个目标**。表中是端到端指标，4,501 个召回未命中均计零。CLIP 的 Recall@10 / 20 / 50 / 100 分别为 **3.02% / 4.50% / 7.14% / 9.98%**。

| 方法 | 训练种子 | HR@3 | HR@10 | NDCG@3 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| CLIP 原顺序 | — | 1.28% | 3.02% | 0.01008 | 0.01607 |
| Zero-shot Qwen | — | 0.82% | 2.44% | 0.00631 | 0.01202 |
| CLIP / zero-shot 排名融合 | — | 1.28% | 3.02% | 0.01008 | 0.01607 |
| SFT · random | 2025 | 2.60% | 4.96% | 0.01971 | 0.02817 |
| SFT · retrieved | 2025 | 1.20% | 2.74% | 0.00895 | 0.01409 |
| DPO · random | 2025 | 2.58% | 5.24% | 0.01992 | 0.02952 |
| DPO · retrieved | 2025 | 1.44% | 3.70% | 0.01075 | 0.01857 |
| HaNoRec · random | 2025 | 2.50% | 4.88% | 0.01880 | 0.02731 |
| HaNoRec · retrieved | 2025 | 2.60% | 4.98% | 0.01982 | 0.02834 |
| SFT · random | 2026 | 2.72% | 5.02% | 0.02080 | 0.02884 |
| SFT · retrieved | 2026 | 1.28% | 2.74% | 0.01059 | 0.01581 |

- **SFT 和 DPO 的已完成对照中，随机负例表现更好。** SFT random 在 2025 和 2026 的 NDCG@10 分别提高 **+0.01408** 和 **+0.01303**，DPO random 在 2025 提高 **+0.01095**。三个配对 bootstrap 95% 区间均高于零。2026 的两组 SFT 使用不同的 GPU 环境。
- **两组 HaNoRec 呈现不同结果。** Seed 2025 中，HaNoRec retrieved 相对同采样的 DPO 将 NDCG@10 从 **0.01857** 提到 **0.02834**，HaNoRec random 则从 **0.02952** 降到 **0.02731**。HaNoRec 内部，retrieved 的 NDCG@10 高出 **0.00103**，HR@10 相差 **0.10 个百分点**且配对 95% 区间包含零。HaNoRec 与 DPO 使用不同的训练硬件和软件环境。
- **V1 验证集最高点估计是 DPO random 2025。** HR@10 为 **5.24%**，NDCG@10 为 **0.02952**。相对其 SFT random 起点，NDCG@10 增量为 **+0.00135**，95% 区间 **[−0.00030, +0.00311]**，仍不足以确认 DPO 的额外收益。
- **召回和重排各有瓶颈。** 90.02% 的目标未进入候选集。在已召回的 499 人中，DPO random 2025 的条件 HR@10 从 CLIP 的 **30.26%** 提高到 **52.51%**。在 L40S 的 Top-100 单查询试测中，候选 batch 1 的 CPU 召回 P50 约 **6.15 毫秒**，Qwen 重排 P50 约 **12.83 秒**。

**Seed 2025 的六组验证对照已齐**，加上 seed 2026 的两组 SFT，共有 **8 组已核验的训练结果**。其余种子和冻结测试集结果待补。完整的条件指标、配对区间、耗时及复现记录见 [MicroLens 实验报告](reports/microlens_validation_report.md)。

## 运行与复算

- [MicroLens 运行手册](docs/final_pipeline.md) 包含单卡环境、训练、断点续跑、评分和测试。
- [数据和输出接口](docs/interfaces.md) 说明 `MMRR_DATA_ROOT` 和 `MMRR_OUTPUT_ROOT` 的目录约定。
- [Qwen 重排交接指南](docs/qwen_lab_handoff.md) 保留已归档的候选设置。复算可从 [自然候选零样本分数](reports/rerank/interest100_hits/val.jsonl) 开始。
- [最终结果模板](reports/final_results_template.md) 用于在完整种子结果和测试结果齐备后填写。

在仓库根目录可用 CPU 复算归档基线。输出目录需选一个尚未使用的路径。

```bash
python -m pip install -e . numpy pillow
python scripts/pipeline.py evaluate --manifest manifests/microlens/val_interest_max_last_025_a0p5_top100.jsonl --scores reports/rerank/interest100_hits/val.jsonl --catalog-size 19220 --output outputs/archive_check
```

复算已合并的验证结果时，将 `pipeline.py report` 的 `--results` 指向 `outputs/final/val`。实验归档、权重和评分文件的位置见 [产物索引](reports/microlens_validation_report.md#artifact-index)。

## 仓库导航

| 路径 | 内容 |
|---|---|
| `src/mmrr/data/`、`src/mmrr/models/` | 数据加载、候选提示词、CLIP 编码、Qwen 打分 |
| `src/mmrr/train.py`、`src/mmrr/hars.py` | LoRA 训练、DPO 和 HaNoRec、HaRS 近邻预处理 |
| `scripts/pipeline.py`、`src/mmrr/eval/` | 训练、评分、比较、汇总和推荐演示入口 |
| `manifests/microlens/`、`configs/` | 固定候选清单和实验矩阵 |
| `reports/` | 验证分析、召回和重排历史实验、结果模板 |

## 实验结果与模型下载

已整理的验证指标、配对排名、评分和训练配置见 [实验文件](reports/artifacts/microlens/README.md)。该目录说明了替代编号格式、完整性检查和缺失文件。8 个正式 LoRA adapter 及 SHA-256 校验文件见 [GitHub Release](https://github.com/daniel-guooo/mm-retrieval-rerank/releases/tag/microlens-artifacts-20261204)。
