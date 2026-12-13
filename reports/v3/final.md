# V3 最终报告

> 状态：骨架。三个种子的定稿精排（`ranker_v2_s{2025,2026,2027}`）与蒸馏粗排（`prerank_v2_s{种子}`）到齐后，由 `v3-seed-eval`、`v3-freeze`、`v3-test-once` 的输出填写。标「待填」的数字尚未产生。

协议 A，MicroLens（HaNoRec 子集）：验证集 5,000 名用户、测试集 5,000 名用户（与验证集互斥），全库 19,220 个视频，端到端口径（分母为全部评估用户，漏召回计零，排除历史）。所有区间都是按用户重采样 2,000 次的配对 bootstrap 95% 区间。设计文档：[短视频推荐系统 V3 项目设计文档](https://claude.ai/artifact/9uvbddZkqTkRSWWM5xYXR7)（第 11 节评估协议、第 13.12 节本工作流）。

## 1. 结论

待填：一句话结论（V3 相对 V2 冻结版在验证集三个种子和测试集上的 HR@10 / NDCG@10 差与区间、P95）。

| 验收项（设计文档 13.12） | 门槛 | 结果 | 是否达到 |
|---|---|---|---|
| 完整 V3 验证集 HR@10 | ≥ 12.40% | 待填（三种子） | 待填 |
| NDCG@10 相对 V2 冻结版配对区间下界 | > 0，至少 2 个种子，均值为正 | 待填 | 待填 |
| 单线程端到端 P95 | < 50 ms | 待填（云端交替测量；笔记本数字由用户机器补测） | 待填 |
| 测试集结论与验证集方向一致 | 一致 | 待填 | 待填 |
| `frozen_v3.json` 的哈希可复现测试结果 | `v3-freeze --check` 无差异 | 待填 | 待填 |

## 2. 定稿配置

主线是 `configs/v3/serve.json`，三段模型取同一个种子（2025，事先指定，没有按验证集挑种子）：

| 阶段 | 产物 / 配置 | 来源 |
|---|---|---|
| 物品表示 | `artifacts/ws3/vectors_aligned`（行为对齐 128 维）、`semantic_ids`（RQ-KMeans 3 × 256）、`item_table`、`hashtags` | WS3 |
| 用户模型 | `artifacts/ws4/user_model_ws3_v2_s2025`（ID + 语义 ID + 对齐向量，因果 Transformer，全量 softmax CE，历史 50） | WS4 |
| 召回与合并 | `configs/v3/retrieval.json`：六路配额 seq 500 / multi 20 / cf 25 / cluster 50 / cold 25 / explore 10，预算 650，seq 加权 RRF（权重 8，常数 60） | WS5 |
| 粗排 | `artifacts/ws5/prerank_v2_s2025`（从精排蒸馏），保留前 200 | WS5 |
| 精排 | `artifacts/ws6/ranker_v2_s2025`（目标注意力 + RankMixer，组内 softmax + 难负例加权 + logQ 校正） | WS6 |
| 列表规则 | `configs/v3/slate.json`：MMR λ = 0.5（待按定稿精排复核）、第 8 位探索位、打散关闭 | WS7 |
| 降级链 | 第 9.3 节全部故障，V2 冻结版作为第 2 级降级 | WS7 |

种子 2026、2027 的链路是同一份 serve.json 换成对应种子的三段产物（`configs/v3/release.json` 的 `chain` 模板），不另调参数。`v3-seed-eval` 和 `v3-freeze` 会检查粗排和精排记录的用户模型与服务用的用户模型是同一个（`release.spec.check_chain`）。

## 3. 验证集：三个种子

`python scripts/pipeline.py v3-seed-eval --record --benchmark`，每个种子跑完整 `recommend()` 链路（用户模型 → 六路召回 → 粗排 → 精排 → 列表规则），与 V2 冻结版（HR@10 11.40%、NDCG@10 0.06608）配对。

| 种子 | HR@10 | NDCG@10 | ΔHR@10 [95% 区间] | ΔNDCG@10 [95% 区间] | 列表规则前 NDCG@10 | coverage@10 | 低频目标 HR@10 | 端到端 P95（V2 同机） |
|---|---:|---:|---|---|---:|---:|---:|---|
| 2025 | 待填 | | | | | | | |
| 2026 | 待填 | | | | | | | |
| 2027 | 待填 | | | | | | | |
| 均值 | 待填 | | | | | | | |

第 11.3 节判定：待填（区间下界 > 0 的种子数、均值、延迟）。

第一版链路（`user_model_idclip_v1_s2025` + `pool_v1` + `prerank_v1` + `ranker_v1`，种子 2025）用同一评估代码复跑：待填（WS7 报告为 HR@10 13.26%、NDCG@10 0.07667）。

## 4. 测试集（只跑一次）

待填。冻结后 `python scripts/pipeline.py v3-test-once` 在同一次运行里评估 V2 冻结版（`seed_outputs/v2_reference/test_only_frozen_v2/`）、V3 主线和冻结前写进 `frozen_v3.json` 的对照：

| 系统 | 说明 | HR@10 | NDCG@10 | 对 V2 ΔNDCG@10 [95% 区间] | 主线对它 ΔNDCG@10 [95% 区间] |
|---|---|---:|---:|---|---|
| `v2_frozen` | V2 冻结版回放 | 待填 | | — | |
| `v3_mainline` | V3 主线（种子 2025） | | | | — |
| `v3_mainline_before_slate` | 同一次运行，列表规则之前的精排顺序 | | | | |
| `v3_s2026`、`v3_s2027` | 同一链路的另两个种子 | | | | |
| `v3_no_ranker` | 去掉精排，WS7 融合兜底 | | | | |
| `ws4_user_model` | WS4 用户模型单独全库排序 | | | | |
| `ws2_sasrec_ce` | 最强标准基线 SASRec-CE（历史 50） | | | | |

测试集结论与验证集是否同向：待填。

## 5. 消融矩阵（第 11.5 节）

单种子（2025），验证集。数字取自各工作流报告和运行记录；本节只汇总，口径以原报告为准。

| 因素 | 档位与结果 | 结论 | 出处 |
|---|---|---|---|
| 历史长度（用户模型） | 50：NDCG@10 0.0694；20、5：WS4 进行中（20 约 0.070） | 待填 | [WS4 §5](ws4-user-model.md) |
| 历史长度（纯 ID 基线） | SASRec-CE 50 / 5：NDCG@10 0.0583 / 0.0576（3 种子） | 验证用户平均 6.1 条历史，上限 5 与 50 几乎没有差别 | [WS2 §4](ws2-baselines.md) |
| 历史长度（精排） | 5 / 20 / 50：WS6 进行中 | 待填 | [WS6](ws6-ranker.md) |
| 物品编码输入 | ID + 语义 ID + 对齐向量 0.06941；ID + CLIP 0.06737；ID + 语义 ID 0.06843；语义 ID + 对齐向量（无 ID）0.04392；纯 ID：WS4 进行中 | ID 是协同信号主体（去 ID −0.025）；内容分支对头部指标影响在噪声内，但提高覆盖率 3 点、低频 HR@10 0.9 点 | [WS4 §5](ws4-user-model.md) |
| ID 频次阈值 τ | 3（定稿）；10 不高于 3；1、5：WS9 补跑中 | 待填 | 本报告 §5.1 |
| 对齐方式 | 原始 CLIP R@400 18.04%；只用转移对 32.48%；共现 + 转移 34.26%（4 轮），定稿 35.62% | 共现对贡献 +1.8 点，logQ 校正 +4.0 点 | [WS3 §5](ws3-items.md) |
| 召回路线 | 逐路去掉：seq −41.30、cluster −0.46、cf −0.06、multi +0.10、explore +0.10、cold +0.18（池 Recall，点） | 总体池 Recall 与 seq@650 持平；cluster 是唯一去掉后明显下降的路；cold、explore 贡献低频与零频命中 | [WS5 表 2、表 3](ws5-retrieval.md) |
| 粗排 | 无粗排（精排看全 650）HR@10 13.34%；自启动粗排前 200 13.30%；seq 前 200 13.14%；蒸馏：待填 | 粗排前 200 保留精排前十命中的 99.70% | [WS5 表 5、表 8](ws5-retrieval.md)、[WS6](ws6-ranker.md) |
| 精排（第 8.5 节） | 同一 V2 Top-400 池：WS6 精排 HR@10 12.90% vs V2 DIN 11.40%；其余（ID、拼接 vs token 混合、α、去路线 / 热度特征、训练数据量）：WS6 进行中 | 待填 | [WS6](ws6-ranker.md) |
| 列表规则 | λ 扫描、MMR / 打散 / 探索位开关：待按定稿精排重跑 `v3-slate --serve --sweep` | 第一版：λ = 0.5 + 探索位代价 −0.00018 NDCG@10（区间跨 0），覆盖率 +1.9 点，低频占比 8.7% → 11.3%；打散代价 0.004–0.008，关闭 | [WS7 §12](ws7-serving.md) |

### 5.1 ID 频次阈值 τ（WS9 补跑）

待填：`v3-fit-user-model --set id_min_freq={1,5}`，种子 2025，只训练 full，与 τ = 3（`user_model_ws3_v2_s2025`）比较 HR@10、NDCG@10、低频 HR@10。

## 6. 延迟

待填。单线程、200 名验证用户、15 条预热，V3 与 V2 冻结版在同一进程里逐请求交替（`v3-benchmark --v2-baseline`）。

| 阶段 | V3 P50 / P95（ms） | 设计预算 P95 |
|---|---:|---:|
| 用户模型编码 | 待填 | 5 |
| 六路召回 + 合并 | | 8 |
| 粗排 | | 3 |
| 精排 | | 15 |
| 列表规则 | | 1 |
| 端到端 | | < 50 |
| V2 冻结版端到端（同机交替） | | — |

最终数字应在用户笔记本上测（与 V2 历史数字同一台机器），命令和产物清单见 §11。

## 7. 长尾与多样性

待填（三种子均值；V2 冻结版 coverage@10 44.2%、低频视频在前十占比 8.7%、低频目标 HR@10 4.43%）。

## 8. 失败的尝试与负结论

- **设计默认召回配额不如 seq 单路。** seq 300 / multi 160 / cf 150 / cluster 50 / cold 50 / explore 20 的合并池 Recall 58.30%，比同大小 seq 低 2.7 点：cf 前 150 名里平均 112 个是新物品，命中率低于被挤掉的 seq 尾部。调到 seq 500 后与 seq 持平，但在四个用户模型上「合并池 − seq@650」= +0.18 / +0.22 / +0.18 / −0.38 点，没有一个显著。多路召回的价值在精排看到的路线特征和低频候选，而不在池 Recall。（WS5）
- **列表打散代价超出预算。** 第一层语义 ID 建在行为对齐向量上，同簇就是常被连着看的视频，强制打散把命中挤出前十（NDCG@10 −0.004 到 −0.008）。代码保留、默认关闭。（WS7）
- **WS6 精排第一次训练全 650 池 HR@10 只有 9.80%。** 训练组按池序存放，而粗排头部按 seq 名次选取，logQ 校正加错了对象，非 seq 路候选被系统性高估（模型前十里 cf 路占 49%，池里只占 3.8%）。修复后 13.34%。（WS6）
- **精排 `pool_score` 训练与服务不一致。** 训练用等权 RRF，服务用 seq 加权 RRF，`slate_v3` 作废；WS6 #17 修复后重跑为 `slate_v4`。（WS6、WS7）
- **加大 dropout / ID dropout 不提高用户模型峰值**，只让收敛变慢；温度 0.1、τ = 10 都不比默认好。（WS4）
- **纯内容（无 ID）用户模型远低于 V2**：HR@10 8.18%，相对 V2 −3.22 点 [−4.00, −2.40]。（WS4）
- **精排兜底只用 V2 DIN 比直接按粗排分排序还差**（NDCG@10 0.06633 vs 0.07110），因此兜底改成等权 z-score 融合。（WS7）
- **合并池在 11–100 次频次组上比 seq@650 低 0.7 点**：名额让给了专找低频视频的路。（WS5）
- **视频帧没有编码**：帧不在数据包内，帧特征一直是可选项，主线只依赖 CLIP、hashtag 和对齐向量。（WS3）
- 待补：定稿链路上新的负结论（例如列表规则在定稿精排上的代价、蒸馏粗排是否优于自启动粗排）。

## 9. 与工业做法的对应

| V3 的做法 | 对应的公开做法 | 本项目的差异与取舍 |
|---|---|---|
| 召回 → 粗排 → 精排 → 列表的四级漏斗，每级有 P95 预算，任何一级失败都退到下一级（第 2 级退到 V2 冻结版） | YouTube 两段式漏斗（[Covington et al., RecSys 2016](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/)）；抖音、快手的多级级联 | 规模小（19,220 个视频），所以召回直接全库打分；降级链每一级都有单元测试 |
| 因果 Transformer 用户模型，所有位置做全库 softmax CE，余弦打分 + 温度 | SASRec 的序列建模；Meta [HSTU](https://arxiv.org/abs/2402.17152) 的生成式序列推荐；全量 softmax 对比负采样（本项目 WS2：CE 比 BCE + 8 负样本 HR@10 高 3.3 点） | 目录小，全量 softmax 可直接算，不需要采样 softmax；HSTU 也作为基线复现（WS2） |
| 物品向量 = ID + 语义 ID + 行为对齐的多模态向量；对齐器用共现 / 转移对做对比学习，再用 RQ-KMeans 量化成 3 × 256 语义 ID | 快手 [QARM](https://arxiv.org/abs/2411.11739)（多模态表示对齐到推荐目标再量化）；Google [TIGER](https://arxiv.org/abs/2305.05065)、快手 [OneRec](https://arxiv.org/abs/2506.13695) 的语义 ID（OneRec 用 RQ-Kmeans） | 语义 ID 只作为特征和 cluster 召回路，没有做生成式召回（设计文档 10.3 为可选） |
| 六路召回（seq、多兴趣、协同、语义簇、冷启动、探索）+ 配额合并 + seq 加权 RRF | 工业界多路召回 + 配额 / 融合的通行做法；多兴趣召回（MIND、ComiRec 一类） | 配额在验证集上调；合并池总体 Recall 与 seq 单路持平，多路的价值在低频候选和给精排的路线特征（WS5） |
| 粗排：小模型给 650 个候选打分留 200；由精排蒸馏 | 阿里 [COLD](https://arxiv.org/abs/2007.16122) 等粗排；粗排向精排对齐 / 蒸馏 | 粗排前 200 保留精排前十命中 99.70% |
| 精排：候选对完整历史做目标注意力 + 特征组 token 的 RankMixer 块；组内 softmax、难负例加权、logQ 校正 | 阿里 [DIN](https://arxiv.org/abs/1706.06978) 的目标注意力；字节 [RankMixer](https://arxiv.org/abs/2507.15551) 的 token 混合；Google 的采样偏差校正（[Yi et al., RecSys 2019](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/)） | 宽 64、2 块、278 万参数，CPU 单线程 200 候选 P95 约 12 ms |
| 列表层：MMR 多样性、第 8 位探索位、可选打散 | 抖音、快手的列表打散与探索流量 | 打散在本数据上代价过大，关闭（§8） |
| 冻结配置哈希、预先声明对照、测试集只跑一次、多种子 + 配对 bootstrap 判定 | 线上 A/B 的事先登记与护栏指标；离线评估的种子方差控制 | 只有离线回放，没有线上实验；反馈与流式更新（WS8）是研究分支 |

## 10. 口径与已知问题

- **名次并列**：WS2 用期望名次，WS4 `rank_of` 按物品 ID 打破并列；神经模型上两者相同。本报告的单模型对照用按 ID 打破并列（与 WS4 一致）；服务链路的名次来自确定的列表顺序，不存在并列。
- **排除历史**：V2 代码也排除历史；V3 全部默认排除历史。
- **验证集偏乐观**：验证集同时用于 WS4 早停、WS5 配额、WS6 早停、WS7 λ 选择，验证数字有选择偏差。测试集只在冻结后跑一次，是诚实的结论。
- **V2 测试数字此前已公开**：V2 冻结版的官方测试结果（HR@10 11.64%、NDCG@10 0.07199，见仓库首页）在 V3 开发前就已发布；V3 开发期间没有任何线程读取测试回放文件（`metrics.v2_reference_ranks("test")` 默认拒绝），`v3-test-once` 是 V3 第一次接触测试集。
- **长尾曝光**：V3 的覆盖率和低频曝光低于 V2（见 §7），报告如实列出。

## 11. 复现

```bash
source scripts/v3/setup_env.sh
python scripts/pipeline.py v3-prepare-queries
python scripts/pipeline.py v3-seed-eval --record --benchmark      # 三个种子，验证集
python scripts/pipeline.py v3-freeze --check                      # 重算 reports/v3/frozen_v3.json 的全部哈希
python scripts/pipeline.py v3-test-once --rehearse                # 在验证集上演练测试流程（不读测试集）
python scripts/pipeline.py v3-benchmark --v2-baseline             # 延迟（应在与 V2 相同的机器上）
python scripts/pipeline.py v3-leaderboard
```

`frozen_v3.json` 记录：全部 `configs/v3/*.json` 与 V2 配置、每个对照展开后的服务配置、各对照读取的已发布产物（MANIFEST 哈希，冻结时逐文件重算）、数据包 `SHA256SUMS`、本地 MicroLens 切分和 CLIP 缓存、验证 / 测试查询表的内容哈希、代码摘要（`src/mmrr` 与 `scripts/pipeline.py`），以及预先声明的对照和判定规则。测试运行记录带 `split=test`、`frozen=true` 和记录哈希。
