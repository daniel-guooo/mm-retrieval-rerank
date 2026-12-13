# V3 重排与服务运行手册（WS7）

`recommend(history, k)` 接收从旧到新的原始视频 ID，始终返回 k 条，并说明走了哪些降级。列表规则和降级链见设计文档第 9 节，结果见 [WS7 报告](../reports/v3/ws7-serving.md)。

## 常用命令

先在仓库根目录 `source scripts/v3/setup_env.sh`，并运行一次 `python scripts/pipeline.py v3-prepare-queries`。

```bash
# 单条请求（空历史也可以）
python scripts/pipeline.py v3-recommend --history 3176 16351 17865 17698 --k 10
python scripts/pipeline.py v3-recommend --request-id anon

# 验证集批量列表：--serve 用 recommend() 自己的输入（推荐）；不加时读文件（WS5 pool_v1 + WS6 ranker_v1，否则 V2 替身）
python scripts/pipeline.py v3-slate --serve --sweep               # λ 扫描 + 规则消融，写 sweep.json
python scripts/pipeline.py v3-slate --candidates <pool.jsonl> --scores <scores.jsonl>

# 延迟：单线程、200 名验证用户、15 条预热；--v2-baseline 在同一进程交错计时 V2 冻结版
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/pipeline.py v3-benchmark --v2-baseline --output <bench.json>

# 正式运行：写运行记录、发布产物（名字不能重复）
python scripts/pipeline.py v3-slate --serve --sweep --record --benchmark <bench.json> --publish <新产物名>
python scripts/pipeline.py v3-leaderboard
```

`v3-slate` 的输出在 `$MMRR_OUTPUT_ROOT/v3/slate/<run-id>/`：`slate.jsonl`、`ranks.jsonl`、`ranks_before.jsonl`、`metrics.json`、`slate_config.json`、`meta.json`，加 `--sweep` 时还有 `sweep.json`。`ranks.jsonl` 可直接给 `v3-compare --variant`。测试集只允许 WS9 在冻结后用 `--split test --allow-test` 运行。

## 列表规则配置（`configs/v3/slate.json`）

| 字段 | 当前值 | 说明 |
|---|---|---|
| `window` | 50 | 列表层只在精排前 50 里挑选 |
| `mmr.lambda` | 0.6 | 由 `--sweep` 选出：NDCG@10 下降 ≤ `max_ndcg_drop` 的最小 λ（其余规则按配置开关） |
| `dispersal.enabled` | false | 已实现；在当前候选上代价 0.004–0.008 NDCG@10，默认关闭 |
| `explore.position` | 8 | 探索位；候选来自 `explore`/`cold` 路，候选池没有这两路时用训练频次 ≤ 10 |
| `explore.min_ratio`、`percentile` | 0.5、50 | 低于窗口内中位相关性的一半则不插入 |

每条输出的 `reasons`：`rank`（精排自己的选择）、`mmr_swap`、`dispersal_swap`、`explore`、`popularity`。

## 接入 WS4、WS5、WS6（只改 `configs/v3/serve.json`）

路径写成 `shared:`（共享包）、`output:`、`data:` 前缀或仓库相对路径，不写绝对路径。

```json
"user_model": {"path": "shared:artifacts/ws4/<name>", "fold": null},
"retrieval":  {"factory": "mmrr.v3.retrieval.<module>:<function>", "config": "configs/v3/retrieval.json"},
"prerank":    {"factory": "mmrr.v3.prerank.<module>:<function>", "path": "shared:artifacts/ws5/<name>"},
"ranker":     {"factory": "mmrr.v3.ranker.<module>:<function>", "path": "shared:artifacts/ws6/<name>"}
```

- 用户模型默认用 WS4 的 `UserModel.load(path, fold)`，也可以给 `factory`。每个请求只 `encode` 一次。
- 工厂函数签名统一为 `factory(spec: dict, context: ServeContext)`。`context` 带 `user_model`、`items`（WS3 特征）、`v2`（V2 降级层）和完整配置。
  - 召回工厂返回 `{路名: Route}`，`Route.retrieve(state, k) -> [[(item_id, score), ...]]`（设计 4.3）。配额取 `spec["quotas"]`，否则取 `config` 文件里的 `quotas`；预算取 `spec["budget"]`，否则取 `config` 里的 `budget`，再否则为配额之和。可选 `"merge": "module:function"`，工厂返回 `merge(outputs, quotas, budget) -> [pool]`，`outputs` 是批量形式 `{路名: [每个请求的列表]}`（设计 4.3，`recommend` 每次传一个请求）；不给时用 `serve.quota_merge`（第 7.2 节：按配额取、去重、保留所有路的分数和名次、按路顺序补足）。
  - 粗排和精排工厂返回 `Scorer`，`score(state, pools) -> [np.ndarray]`，分数与 `pool.items` 逐位对应。粗排保留前 `prerank_keep`（200）个。
  - 用户模型若有 `score_all(state)` 和 `item_ids`（WS4 的 `UserModel` 有），精排不可用时它的分数进入融合兜底（见下）。
- 候选池对象只需要 `items`、`route_scores`、`route_ranks`，有 `sources` 和 `subset(indices)` 更好；WS5 的 `CandidatePool` 直接可用，WS7 自己的替身是 `mmrr.v3.slate.types.Pool`。
- 哪个阶段没配置或加载失败，就走该阶段的降级，接口不变。

## 降级代码

| fallbacks | 含义 | 级别 |
|---|---|---|
| `history_truncated`、`unknown_history_items_ignored` | 历史超过 50 条被截断；未知 ID 被忽略 | 0 |
| `route_failed:<路>`、`prerank_*`、`ranker_*`、`v2_din_*`、`lightgbm_*`、`slate_*`、`deadline:*`、`popularity_backfill` | 局部降级 | 1 |
| `user_model_unavailable`、`user_model_failed`、`routes_unavailable`、`all_routes_failed`、`merge_failed`、`v2_retrieval` | 召回退到 V2 三路 | 2 |
| `empty_history`、`v2_retrieval_failed` | 热度列表 | 3 |

精排和粗排的兜底：

- 粗排不可用时，按合并器自带的顺序取前 200（WS5 的合并器是 seq 加权 RRF，验证集前 200 召回 42.0%；等权 RRF 只有 36.7%）；候选池没有分数时才用 RRF(60)。
- 精排不可用时，把能拿到的模型分各自在本请求的候选内做 z-score，再等权相加：用户模型分、V2 E2 DIN（DIN 失败换 LightGBM）、粗排模型分（粗排走了兜底就不算）。`model_versions.ranker` 写成 `fusion:user_model+v2_din+prerank` 这样的形式。只剩一个分数时直接用它；一个都没有时用池内顺序。等权、不调参，理由和数字见 [WS7 报告](../reports/v3/ws7-serving.md) 第 11 节。

`configs/v3/serve.json` 已登记第二版链路：WS4 `user_model_ws3_v2_s2025`、WS5 召回（`budget` 650）和粗排 `prerank_ce_v2_s2025`、WS6 精排 `ranker_v2_s2025`，正常请求没有降级码（级别 0）。三个阶段必须建立在同一个 WS4 模型上，换模型时用 `mmrr.v3.release.spec.check_chain` 检查；WS9 冻结时要求它与 `configs/v3/release.json` 的主线一致。`torch_threads`（默认 1）在加载时设置 torch 线程数：单请求很小，torch 默认的多线程会让 P95 从约 20 ms 涨到约 150 ms；0 表示不改。`Recommender.from_config` 会先跑两次预热请求。

`v3-slate --serve` 对每个查询跑 `Recommender.prepare()`（列表规则之前的全部阶段），用这些输入做 λ 扫描、导出和发布，`slate.jsonl` 每行带自己的降级码。

若把 WS4/5/6 都改回 null，每个请求的 fallbacks 是 `user_model_unavailable, v2_retrieval, ranker_unavailable`，级别 2：V2 三路 Top-400 → V2 E2 DIN → V3 列表规则。接上 WS4 用户模型、WS5 召回和粗排、精排仍为 null 时，fallbacks 只有 `ranker_unavailable`，级别 1。

## V2 降级层

`serve.json` 的 `v2` 段指向共享包里的冻结权重：CLIP 缓存 `output:emb/clip-vit-b32/microlens`、`configs/v2/e1.json`、`seed_outputs/v2_frozen_models/models/din-tower` 和 `towers`。V2 模型只读最近 5 条历史。LightGBM 模型不在共享包里，`lightgbm` 为 null 时 DIN 失败直接退到池内顺序；有模型时填它的目录即可。
