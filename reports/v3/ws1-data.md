# WS1 数据卡：MicroLens 对齐、协议 B 时间切分、协议 C KuaiRand

由 `python scripts/pipeline.py v3-data-card` 根据 WS1 产物生成，数字均可复现。产物发布在 `$MMRR_SHARED_ROOT/artifacts/ws1/`，读取前用 `contracts.verify_published` 校验。

## 1. 结论

- **ID 对应率 100%，例外 0 条。** HaNoRec 子集的 50,000 个用户、359,708 条交互与官方 MicroLens-50K 逐用户、逐位置完全一致，用户 ID 和视频 ID 都是恒等映射（没有用到序列哈希或标题回退）。
- 每条交互都接上了官方时间戳（2020-03-05 11:23 至 2022-09-12 20:02，北京时间）；每个用户的时间戳严格递增，没有同一毫秒的并列。
- 协议 B 可以启用，不需要改用 KuaiRand。
- KuaiRand-Pure 规模与官方一致：27,285 用户，1,436,609 条常规交互，1,186,059 条随机曝光交互；视频 7,583 个（以文件为准）。

## 2. ID 核对（v3-verify-ids）

| 检查 | 结果 |
|---|---|
| HaNoRec `Microlens_pairs.csv` vs 官方 `MicroLens-50k_pairs.tsv` | 50,000 / 50,000 用户序列相同（两文件只差换行符：官方 CRLF，HaNoRec LF） |
| HaNoRec train/val/test vs HaNoRec pairs | train 40,000/40,000; val 5,000/5,000; test 5,000/5,000 |
| 官方 `pairs.csv` 按时间排序 vs 官方 `pairs.tsv` | 50,000 / 50,000 用户一致；(user, item) 重复 0；同用户同时间戳 0 |
| 标题文件（视频 ID） | 19,220 / 19,220 条逐字相同 |
| 用户映射 | identity 50,000 |
| 视频映射 | identity 19,220 |
| 时间戳 | 接上 359,708 条；时间倒序的用户 0 |
| 100K 评论交叉验证 | 50K 的 359,708 / 359,708 条交互在 100K 评论里有同一 (user, item) 的评论，说明 50K 与 100K 共用用户和视频 ID |
| 对应率 | 用户 100.00%，交互 100.00%，例外 0 条 |

回退逻辑（标题文本匹配视频、序列哈希匹配用户）已实现并有单元测试，但真实数据没有触发。

## 3. MicroLens 规模与分布

| 协议 A 切分 | 用户 | 交互 | 序列长度 min/p25/p50/p75/p90/p99/max |
|---|---|---|---|
| train | 40,000 | 288,116 | 5 / 5 / 6 / 8 / 11 / 25 / 218 (mean 7.20) |
| val | 5,000 | 35,560 | 5 / 5 / 6 / 8 / 10 / 23 / 123 (mean 7.11) |
| test | 5,000 | 36,032 | 5 / 5 / 6 / 8 / 11 / 25.01 / 104 (mean 7.21) |
| 合计 | 50,000 | 359,708 | 5 / 5 / 6 / 8 / 11 / 24.01 / 218 (mean 7.19) |

验证/测试查询的历史长度（序列长度 − 1，对应设计文档 11.1 的分组）：

| 历史长度 | 全部用户占比 |
|---|---|
| 4 | 40.69% |
| 5 | 21.49% |
| 6–10 | 29.92% |
| 11–50 | 7.78% |
| >50 | 0.12% |

时间分布很集中：2022-06 至 2022-09 占 90.3%，2022-06 之前只有 35,040 条（最早 2020-03）。按月交互数：2022-03 4,394，2022-04 12,986，2022-05 17,207，2022-06 43,335，2022-07 94,842，2022-08 137,336，2022-09 49,155。

视频：19,220 个，ID 范围 1–19,738（官方 100K 目录 19,738 个，50K 用到其中 19,220 个）。协议 A 训练频次：0 次 282，1–10 次 10,241，11–100 次 8,591，>100 次 106。

## 4. 物品表（items/item_table.parquet）

契约列：item_id、row、title、hashtags、train_freq、has_cover、has_frames、likes、views；追加列：category（100K tags_to_summary）、cover_path、first_seen_ms、last_seen_ms、n_interactions、n_comments_100k。

| 字段 | 说明 | 缺失率 |
|---|---|---|
| row | row = 2 + index in item_ids.npy (0 = PAD, 1 = UNKNOWN)，与 V2 CLIP 缓存行一致 | 0.00% |
| hashtags | text after '#', cut at punctuation, at most 6 words, lower-case, unique；17,113 个视频有标签，共 16,411 个不同标签，平均每个 2.08 个 | 10.96%（无 #） |
| category | 23 类（Game、Film and Television Works、Anime……） | 0.00% |
| train_freq | count of the item in protocol A train.tsv sequences；训练中未出现 282 个 | 0.00% |
| has_cover / cover_path | clip_cache.item_has_img (paths not checked: images/ not on this machine)；有封面 19,220 | 0.00% |
| has_frames | 官方 50K 帧尚未下载，全部 False；WS3 拿到帧后更新 | — |
| likes / views | **泄漏风险**：全局快照，含验证/测试用户行为，只供单独标注的消融 | 0.00% |
| first_seen_ms / last_seen_ms / n_interactions / n_comments_100k | **泄漏风险**：用全部用户的交互统计；协议 B 请改用 temporal/interactions.parquet 里切点前的数据 | 0.00% |

`comments_100k.parquet`：100K 评论 719,405 条（100,000 用户、19,738 视频）。官方文件有 40 行缺第二个 TAB、1 行是上一条评论的换行续行，已修复。其中 359,708 条对应 50K 交互并带上 `timestamp`（MicroLens 的交互就是评论），其余属于 50K 以外的用户、没有时间戳：协议 B 下只能保留 `timestamp < cut_val_ms` 的评论（设计文档 3.4）。

## 5. 协议 B 时间切分（data/temporal/）

切点（全局 80% / 90% 分位）：验证期从 2022-08-26 22:28 开始，测试期从 2022-09-04 08:46 开始（北京时间；`cut_val_ms` = 1661524096284，`cut_test_ms` = 1662252378247）。

| 切分 | 交互 | 占比 | 查询（有历史） | 用户 | 日期 | 目标为训练期未见视频 |
|---|---|---|---|---|---|---|
| train | 287,766 | 80.00% | 238,350 | 49,416 | 20200305–20220826 | — |
| val | 35,971 | 10.00% | 35,500 | 21,612 | 20220826–20220904 | 18,947（53.4%） |
| test | 35,971 | 10.00% | 35,858 | 20,862 | 20220904–20220912 | 27,071（75.5%） |

- 训练期按天分桶：257 个有交互的日子（`days.parquet`，含每天交互数、用户数、视频数、新视频数）。切点落在一天中间，20220826, 20220904 两天各分成两段，`days.parquet` 里按 (day, split) 各一行。
- 查询：每条有更早交互的交互是一个查询，历史为该用户更早的视频（最多 50 条），`query_id = user__position`。验证期查询的历史可以包含验证期内更早的交互，但不含目标时刻及以后的任何交互；没有更早交互的评估期交互 584 条不作查询。
- 训练期没有交互的用户在验证/测试中贡献的查询：val 987，test 1,901。
- **对 WS8 的提醒**：协议 B 的评估目标一半以上是训练期从未出现的视频（MicroLens 的视频在上传后很短时间内集中被看），纯 ID 模型在协议 B 上会很吃亏，内容特征和增量更新的价值会比协议 A 大。
- 无穿越：`validate_temporal_queries` 拒绝历史时间 ≥ 目标时间或目标落在切分期外的行；`tests/v3/test_data_ws1.py` 在合成数据上逐条核对，并在真实数据上抽样 9,000 个查询逐个历史视频核对时间戳。

## 6. 协议 C KuaiRand-Pure（data/kuairand/）

| 检查 | 文件实际 | 官方说明 | 结果 |
|---|---|---|---|
| 用户 | 27,285 | 27,285 | 一致 |
| 常规交互（两个 standard 日志） | 1,436,609（1,141,112 + 295,497） | 1,436,609 | 一致 |
| 随机曝光交互 | 1,186,059 | 1,186,059 | 一致 |
| 视频 | 7,583（日志 = 特征表） | 正文 7,583 / 统计表 7,551 | 用 7,583；7,551 是常规日志里出现的视频数 |
| 日期 | standard 20220409–20220508，random 20220422–20220508 | 4/08–5/08 | 第一个文件名写 4_08，实际从 4/09 开始 |

完全相同的重复行 21,997 条（standard_4_08_to_4_21 15,609，standard_4_22_to_5_08 6,378，random_4_22_to_5_08 10），已删除，剩 2,600,671 行。规模核对用的是删除前的原始行数。

| 切分 | 来源 | 行 | 用户 | 视频 | 日期 | click | long_view | like | hate | 平均历史长度 |
|---|---|---|---|---|---|---|---|---|---|---|
| train | standard（两个） | 1,414,622 | 27,077 | 7,551 | 20220409–20220508 | 46.4% | 33.6% | 1.86% | 0.05% | 19.2 |
| val | random，< 5/03 | 548,558 | 25,132 | 7,566 | 20220422–20220502 | 16.9% | 8.1% | 0.47% | 0.11% | 26.6 |
| test | random，≥ 5/03 | 637,491 | 26,186 | 7,333 | 20220503–20220508 | 18.2% | 8.8% | 0.49% | 0.11% | 30.9 |

- 标签：click、long_view、like、follow、comment、forward、hate、play_time_ms、duration_ms、is_rand（`labels.parquet`，与 `queries.parquet` 按行对齐）。另派生 watch_ratio、duration_bucket（训练行时长 10 分位）与 watch_pct（桶内观看时长分位，只用训练行拟合，D2Q 做法）。
- long_view 与「播放时长 ≥ min(视频时长, 18 秒)」一致的比例为 99.82%；duration_ms 为 0 的行 65,780 条，duration_bucket = −1、watch_pct 为空。
- 历史：用户在该曝光时刻之前（严格早于 time_ms）点击过的视频，按指针存储：`prefix_end` 指向 `click_sequences.parquet` 的该用户点击序列，`kuairand.histories(...)` 取最后 50 条。
- **时间重叠**：按工作流说明，训练集包含 4/22–5/08 的常规日志，它和随机曝光的验证/测试期同期（`period = eval_window`）。要严格只用更早的数据训练，过滤 `period == "pre_eval"`，或在配置里把 `train_logs` 改成只含 `standard_4_08_to_4_21`。
- `videos_statistic.parquet` 是全局统计（**泄漏风险**），只供消融；`items.parquet` 来自 video_features_basic，缺失：video_duration 239、music_type 203、tag 96 个视频。

## 7. 与 HaNoRec 子集的差异

- 交互完全相同；HaNoRec 只少了官方数据的附加信息：时间戳、likes/views、100K 类目和评论。
- HaNoRec 的 `Microlens_pairs.csv` 其实是 TSV 序列格式（与官方 `pairs.tsv` 相同内容），不是官方带时间戳的 `pairs.csv`。
- 官方 100K 目录有 19,738 个视频，50K 只用到 19,220 个；100K 评论覆盖 10 万用户，其中一半不在 50K。
- 官方帧压缩包和 100K 已提取特征没有放进共享包，本工作流不需要。

## 8. 发布的产物

| 名字 | 内容 | 下游 |
|---|---|---|
| `artifacts/ws1/id_map` | id_map.parquet（hanorec_user、official_user、position、item_id、official_item_id、timestamp、split、day）、verify_report.json | WS3、WS8 |
| `artifacts/ws1/item_table` | item_table.parquet、item_ids.npy、comments_100k.parquet | WS3–WS7 |
| `artifacts/ws1/temporal_split` | interactions.parquet、queries_{train,val,test}.parquet、days.parquet | WS8 |
| `artifacts/ws1/kuairand_pure` | queries.parquet、labels.parquet、click_sequences.parquet、items.parquet、users.parquet、videos_statistic.parquet、report.json | WS8 |

读取：`mmrr.v3.data.ws1_config.resolve(kind)` 优先用本机产物，否则校验并返回共享区的发布版；`microlens_official.read_id_map`、`item_table.read_item_table`、`temporal.read_temporal_queries`、`kuairand.read` 读取时都会做契约校验。
