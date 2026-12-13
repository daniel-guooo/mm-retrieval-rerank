# V3 数据运行手册（WS1）

数据卡与全部数字见 `reports/v3/ws1-data.md`。本页只写怎么跑、怎么读。

## 运行

```bash
source scripts/v3/setup_env.sh
python scripts/pipeline.py v3-verify-ids        # data/id_map/：HaNoRec ↔ 官方 50K，逐 (user, position) 接时间戳
python scripts/pipeline.py v3-item-table        # items/item_table/：物品表 + 100K 评论（带时间戳）
python scripts/pipeline.py v3-temporal-split    # data/temporal/：协议 B（80% / 90% 全局时间分位，按天分桶）
python scripts/pipeline.py v3-kuairand-prepare  # data/kuairand/：协议 C（KuaiRand-Pure）
python scripts/pipeline.py v3-data-card         # 重新生成 reports/v3/ws1-data.md
```

输出写在 `$MMRR_OUTPUT_ROOT/v3/` 下，目录已存在时拒绝覆盖（先删再跑）。每个命令加 `--publish` 会把结果发布到
`$MMRR_SHARED_ROOT/artifacts/ws1/<名字>/`（id_map、item_table、temporal_split、kuairand_pure），名字已存在时拒绝，
要换名发布用 `--publish 新名字`。配置在 `configs/v3/data.json`。全程 CPU，四个命令合计约 1 分钟、峰值内存约 3 GB。

`v3-verify-ids` 有例外时返回非零并拒绝写出；`--allow-exceptions` 写出部分映射和逐条例外（`exceptions.csv`）。
`v3-temporal-split` 只在 ID 核对无例外时运行（否则协议 B 改用 KuaiRand，见设计文档 3.2），`--allow-partial` 可强制只切已对上的用户。

## 读取

```python
from mmrr.v3.data import ws1_config, microlens_official, item_table, temporal, kuairand

id_map = microlens_official.read_id_map(ws1_config.resolve("id_map"))
items = item_table.read_item_table(ws1_config.resolve("item_table"))
val_b = temporal.read_temporal_queries(ws1_config.resolve("temporal"), "val")
queries, labels, meta = kuairand.read(ws1_config.resolve("kuairand"))
seqs = kuairand.load_click_sequences(ws1_config.resolve("kuairand"))
hist = kuairand.histories(seqs, queries["user"], queries["prefix_end"], limit=50)
```

`resolve(kind)` 先找本机输出，没有就用共享区的发布版并先 `verify_published`。各 `read_*` 都做契约校验
（时间穿越、切分边界、行对齐、保留行 0/1）。

## 防泄漏提醒

- 物品表的 likes、views、first_seen_ms、last_seen_ms、n_interactions、n_comments_100k 是全局统计，只供单独标注的消融。
- 协议 B 只用 `split == "train"` 的交互拟合；评论只保留 `timestamp < cut_val_ms` 的。
- 协议 C 默认训练集含与评估期同期的常规日志（`period == "eval_window"`）；严格只用更早数据时过滤 `period == "pre_eval"`。
- KuaiRand 的 `videos_statistic.parquet` 是全局统计，只供消融。
