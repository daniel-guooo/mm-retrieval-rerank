# WS7 重排与服务

列表规则采用 MMR（λ = 0.6）加第 8 位探索位，打散已实现但默认关闭。在 V2 替身验证集（5,000 名用户）上，NDCG@10 从 0.06608 降到 0.06513（−0.00095，在 0.001 的预算内），换来 ILD@10 提高 6.3%、前十覆盖率提高 2.8 个百分点、低频视频在前十的占比从 8.7% 升到 12.4%。`recommend()` 串起全链路，第 9.3 节的每一级降级都有测试。当前 WS4/5/6 尚未发布，请求全部走降级路径（V2 三路召回 + V2 DIN + V3 列表），容器单线程端到端 P95 为 19.7 ms，同机交错测得的 V2 冻结版为 19.4 ms，满足 50 ms 的门槛。

## 1. 交付内容

| 模块 | 内容 |
|---|---|
| `src/mmrr/v3/slate/policy.py` | `SlatePolicy.arrange(pool, scores, k)`：MMR → 打散 → 探索位，每条可单独开关，每个位置记录 reasons |
| `src/mmrr/v3/slate/items.py` | 列表规则用的物品特征：WS3 对齐向量（full）、第一层语义 ID、主话题标签、训练频次 |
| `src/mmrr/v3/slate/metrics.py` | coverage@10、ILD@10、簇熵、低频占比、新颖度、曝光 Gini、lowfreq_HR@10 |
| `src/mmrr/v3/slate/batch.py` | 整个切分的批量列表、λ 扫描、规则消融、导出 |
| `src/mmrr/v3/slate/v2_backend.py` | V2 冻结版作为降级层：三路召回、E2 DIN、LightGBM |
| `src/mmrr/v3/serve.py` | `recommend(history, k)` 与降级链 |
| 命令 | `v3-slate`、`v3-recommend`、`v3-benchmark` |
| 测试 | `tests/v3/test_slate.py`（19 个）、`tests/v3/test_serve.py`（27 个，含 2 个真实数据核对） |

## 2. 输入

WS5 `pool_v1` 和 WS6 `ranker_v1` 尚未发布，按 WS7 任务说明使用替身：`seed_outputs/v2_reference/val_frozen_v2/` 的 Top-400 候选和 DIN 分数（V2 冻结版，历史 5 条）。物品特征用 WS3 已发布的 `vectors_aligned`、`semantic_ids`、`item_table`（均为 full 版本）。替身按 MMR 前的原序重算得到 HR@10 11.40%、NDCG@10 0.06608，与 V2 冻结版一致。

## 3. λ 选择

λ 按「NDCG@10 下降不超过 0.001 的最小 λ」选取。扫描时探索位保持开启（与上线配置一致），从 λ = 1 往下扫，遇到第一个超出预算的 λ 就停止，避免噪声跳过不合格的值。结果选中 λ = 0.6。

| λ | NDCG@10 | 下降 | ILD@10 | 簇熵（bit） | coverage@10 | 低频占比 |
|---:|---:|---:|---:|---:|---:|---:|
| 不重排 | 0.06608 | 0 | 0.1720 | 1.945 | 44.16% | 8.74% |
| 1.0（只开探索位） | 0.06549 | 0.00059 | 0.1760 | 1.962 | 45.88% | 11.99% |
| 0.8 | 0.06531 | 0.00077 | 0.1784 | 1.995 | 46.22% | 12.10% |
| 0.7 | 0.06520 | 0.00088 | 0.1802 | 2.019 | 46.50% | 12.18% |
| **0.6（选中）** | **0.06513** | **0.00095** | **0.1828** | **2.051** | **46.95%** | **12.37%** |
| 0.5 | 0.06474 | 0.00134 | 0.1866 | 2.096 | 47.39% | 12.61% |
| 0.4 | 0.06389 | 0.00218 | 0.1931 | 2.171 | 48.22% | 12.99% |

只开 MMR 时的曲线也记录在 `sweep.json`（λ = 0.6 时下降 0.00070，λ = 0.5 时 0.00126）。

## 4. 重排的代价与收益（λ = 0.6）

配对 bootstrap 按用户重采样 2,000 次，对照为重排前的精排原序（即 V2 冻结版）。

| 规则组合 | HR@10 | NDCG@10 | ΔNDCG@10 [95% 区间] | ILD@10 | 簇熵 | coverage@10 | 低频占比 | 低频目标 HR@10 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 不重排 | 11.40% | 0.06608 | — | 0.1720 | 1.945 | 44.16% | 8.74% | 4.32% |
| 只 MMR | 11.28% | 0.06538 | −0.00070 [−0.00142, +0.00003] | 0.1797 | 2.040 | 45.49% | 9.38% | 4.43% |
| 只探索位 | 11.20% | 0.06549 | −0.00059 [−0.00118, +0.00001] | 0.1760 | 1.962 | 45.88% | 11.99% | 5.20% |
| **MMR + 探索位（上线）** | **11.20%** | **0.06513** | **−0.00095 [−0.00176, −0.00008]** | **0.1828** | **2.051** | **46.95%** | **12.37%** | **5.20%** |
| 只打散（相邻 + 每簇 ≤ 3） | 9.68% | 0.05803 | −0.00805 [−0.00984, −0.00624] | 0.1946 | 2.498 | 44.78% | 9.19% | 3.88% |
| MMR + 打散 + 探索位 | 9.84% | 0.05846 | −0.00762 [−0.00958, −0.00568] | 0.2020 | 2.524 | 47.53% | 12.65% | 4.65% |

上线组合的 HR@10 变化为 −0.20 个百分点，区间 [−0.46, +0.06]。NDCG@10 的代价在统计上存在，但落在 0.001 的预算内。多样性和长尾指标全部改善：ILD@10 +6.3%，簇熵 +0.11 bit，前十覆盖的视频数 +536 个（8,487 → 9,023），曝光 Gini 0.830 → 0.814，低频目标的 HR@10 +0.89 个百分点。

## 5. 打散默认关闭

打散按设计实现（相邻两条不共享第一层语义 ID 或主话题标签，前十里同一第一层簇最多 3 条），但在这批数据上代价远超预算：

| 打散变体 | ΔNDCG@10 | HR@10 | 簇熵 | 每个列表的换位数 |
|---|---:|---:|---:|---:|
| 相邻（语义 ID + 话题）+ 每簇 ≤ 3（设计原样） | −0.00805 | 9.68% | 2.498 | 3.36 |
| 只限每簇 ≤ 3 | −0.00536 | 9.82% | 2.482 | 2.65 |
| 只限每簇 ≤ 4 | −0.00394 | 10.20% | 2.333 | 1.69 |
| 只限相邻语义 ID | −0.00518 | 10.50% | 2.241 | 2.16 |
| 只限相邻话题 | −0.00077 | 11.32% | 1.960 | 0.62 |

原因：第一层语义 ID 建在行为对齐向量上，同簇就是常被连着看的视频。DIN 的前十平均只覆盖约 3.9 个有效簇（簇熵 1.95 bit），下一条目标也多在这些簇里，强制打散会把命中挤出前十。只限相邻话题的代价小，但多样性几乎不变，也不值得开。配置里 `dispersal.enabled = false`，代码和测试保留；WS5/WS6 的新候选和分数到位后 `v3-slate --sweep` 会重新给出这张表，WS9 可以按产品需要打开。

## 6. 探索位

替身候选池没有 `explore`、`cold` 两路，探索资格按冷启动路的定义改用「训练出现 ≤ 10 次」。设计说列表层在精排前 50 里选 10 条，所以探索候选也限定在前 50 内，阈值是窗口内 min-max 归一化分数的中位数的一半。5,000 个列表里：29.9% 插入了探索位，46.8% 的列表前十本来就有低频视频（不再插入），7.5% 低于阈值，15.8% 前 50 里没有低频视频。WS5 发布后按路线来源判断资格，插入率会变化，需要重跑。

## 7. 延迟

云端容器（4 核共享 CPU）单线程，200 名验证用户、15 条预热，模型和向量已加载。V3 和 V2 冻结版在同一进程里对同一请求交错执行（轮流先后），共享 CPU 的噪声对两者相同。

| 阶段 | V3 P50 / P95（ms） | V2 冻结版 P50 / P95（ms） | 设计预算 P95 |
|---|---:|---:|---:|
| 用户模型编码 | 0.01 / 0.02（未发布，跳过） | — | 5 |
| 召回与合并 | 11.86 / 14.30（V2 三路） | 11.76 / 14.63 | 8 |
| 粗排 | 0 / 0（V2 池不经粗排） | — | 3 |
| 精排 | 3.38 / 4.47（V2 DIN） | 3.71 / 4.89 | 15 |
| 列表 | 0.56 / 0.71 | 0.04 / 0.07 | 1 |
| **端到端** | **15.86 / 19.66** | **15.44 / 19.41** | **< 50** |

同一请求上 V3 比 V2 平均多 0.18 ms（另一轮 0.25 ms，P95 24.7 ms 对 24.0 ms），差值就是列表规则。召回超出设计里 8 ms 的分项预算是 V2 三路本身的耗时（V2 报告在笔记本上为 8.7 ms），V3 六路召回到位后需要重测。笔记本上的最终数字按计划留到 WS9 冻结时测。

## 8. 降级链与测试覆盖

每次降级把代码写进 `Slate.fallbacks`，`fallback_level` 取最严重的一级（0 = 完整 V3，1 = 局部降级，2 = 退到 V2 召回，3 = 热度）。

| 故障 | 降级到 | fallbacks | 测试 |
|---|---|---|---|
| 用户模型不可用 / 报错 | V2 三路召回 Top-400 | `user_model_unavailable` / `user_model_failed`, `v2_retrieval` | `test_user_model_unavailable_goes_to_v2_retrieval_and_din`、`test_user_model_failure_is_recorded` |
| 未配置 V3 召回 | V2 三路召回 | `routes_unavailable` | `test_missing_routes_with_user_model_goes_to_v2_retrieval` |
| 单路召回失败 | 其余路按配额比例补足 | `route_failed:<路>` | `test_single_route_failure_refills_quota_proportionally` |
| 全部召回或合并失败 | V2 三路召回 | `all_routes_failed` / `merge_failed` | `test_all_routes_failing_goes_to_v2_retrieval`、`test_merge_failure_goes_to_v2_retrieval` |
| V2 召回也失败 | 训练热度作候选池 | `v2_retrieval_failed` | `test_v2_retrieval_failure_falls_to_popularity_pool` |
| 粗排不可用 / 报错 / 输出不对齐 | RRF(60) 取前 200 | `prerank_unavailable` / `prerank_failed` | `test_prerank_fallback_uses_rrf_top_keep`（3 种） |
| 精排不可用 / 报错 | V2 E2 DIN | `ranker_unavailable` / `ranker_failed` | `test_ranker_fallback_uses_v2_din`（2 种） |
| DIN 不可用 / 报错 | LightGBM，再退到池内顺序 | `v2_din_*`, `lightgbm_*` | `test_din_failure_uses_lightgbm_then_pool_order` |
| 列表规则不可用 / 报错 | 精排原序 | `slate_unavailable` / `slate_failed` | `test_slate_failure_returns_ranker_order`（2 种） |
| 空历史 / 历史全是未知 ID | 热度 + 1 个探索位 | `empty_history` | `test_empty_or_unknown_history_gives_popularity_with_explore`（2 种） |
| 超过请求截止时间 | 跳过粗排和精排 | `deadline:prerank`, `deadline:ranker` | `test_deadline_skips_prerank_and_ranker` |
| 结果不足 k 条 | 热度补足 | `popularity_backfill` | `test_backfill_when_pool_is_too_small` |

真实数据核对：V2 降级层对第一名验证用户重建的 Top-400 候选与冻结版逐条相同，DIN 分数差小于 2e-6；对非 V2 来源的候选池（顺序打乱）重建 V2 路线特征后，分数差小于 1e-4（来自冻结文件的 6 位小数舍入）。

## 9. 产物与运行记录

- `artifacts/ws7/slate_v1/`：`slate.jsonl`（5,000 行，通过 `validate_slate_row`）、`ranks.jsonl` 与 `ranks_before.jsonl`（可直接给 `v3-compare`）、`metrics.json`、`sweep.json`（λ 曲线、消融、打散变体）、`benchmark.json`、`slate_config.json`、`meta.json`。
- `reports/v3/runs/ws7-slate-v2standin-s2025.json`，已进 `leaderboard.csv`。记录里的 `git_commit` 是运行时的 v3 基线 e48e59b（WS7 代码当时尚未提交）。
- 配置：`configs/v3/slate.json`（sha256 8331782b…）、`configs/v3/serve.json`。

## 10. 做过的取舍

- 探索候选的范围：第一版在整个 400 候选里找最高分的低频视频，插入率 56%，NDCG@10 代价 0.00098。改为只在精排前 50 里找（与「列表层在精排前 50 里选出 10 条」一致）后，插入率 32%，代价 0.00059，低频占比收益保留大半。
- λ 的选取把探索位一起算进预算。若只看 MMR 单独的曲线也选 0.6，但两者叠加是 0.00095，贴着 0.001 的上限，WS5/WS6 换输入后可能需要退到 0.65 或 0.7。
- `reasons` 记录「哪条规则推翻了精排在这个位置的选择」：`rank` 表示精排自己的下一选择，`mmr_swap`、`dispersal_swap`、`explore` 表示被该规则换掉。被挤后的连带位移不算换位。

## 11. 未完成与后续

1. WS4 用户模型、WS5 召回与粗排、WS6 精排发布后，只改 `configs/v3/serve.json`（接口见 `docs/v3_serving.md`），重跑 `v3-slate --sweep --record --publish slate_v2` 和 `v3-benchmark --v2-baseline`。V3 完整链路的延迟和重排代价都要在那时重测。
2. 笔记本上的最终延迟由 WS9 冻结时测。
3. 设计里的快速贪心 DPP（MMR 的替代）没有实现，MMR 的代价已在预算内。
