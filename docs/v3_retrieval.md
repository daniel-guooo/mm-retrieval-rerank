# V3 召回与粗排运行手册（WS5）

结果、消融和调参记录见 `reports/v3/ws5-retrieval.md`。本页只写怎么跑、怎么读产物。

## 组成

- 六路召回（`src/mmrr/v3/retrieval/routes/`），每路实现 `Route.retrieve(batch, k)`，返回每个请求的 `[(item_id, score)]`（分数降序，同分按 item id 升序），各自计时：

| 路 | 输入 | 做法 | 配额（设计 → 调后） |
|---|---|---|---|
| `seq` | 用户模型 short 向量 | 对全库精确点积，排除历史；取到 `max(配额, budget)` 供补足 | 300 → 500 |
| `multi` | K=4 个兴趣向量 | 每个兴趣取前 40，按名次交错去重，截到配额，分数取最高兴趣 | 4×40 → 20 |
| `cf` | 最近 5 条历史 | V2 共现 + 顺序转移（每旧一条 ×0.8），两子路各取 2×配额后按 RRF 1:2 融合 | 150 → 25 |
| `cluster` | 完整历史的第一层语义 ID | 历史占比高、seq 前 `seq_window` 占比不到一半的簇按差额分配名额，簇内按用户分数取，跳过 seq 前 `seq_window`（= seq 配额，500） | 50 |
| `cold` | 最近 10 条历史的对齐向量 | 训练出现 ≤10 次的视频，0.75×最大相似度 + 0.25×最近一条相似度 | 50 → 25 |
| `explore` | 用户的第一层簇 | 簇内训练出现 ≤5 次的视频按用户分数排序 | 20 → 10 |

  消融 / 降级路：`clip`（V2 CLIP 内容路）、`two_tower`（V2 双塔，需 `--tower-path`）。在 `configs/v3/retrieval.json` 的 `quotas` 里加上即可启用。
- 合并（`retrieval/base.py::merge`）：每路取前「配额」个，去重；被多路召回的视频在 `route_scores` / `route_ranks` 里保留所有路的分数和名次，没召回的路为 `null`；去重后不足 `budget`（650）时按 seq 后续名次补足（这些候选的 `route_ranks.seq` 大于 seq 配额，sidecar 里计为 `fill`）。池按加权 RRF(60) 排序（`rrf_weights`，默认 seq 8、其余 1），`scores` 就是这个分数，所以池的前 200 也是「粗排不可用」时的降级顺序。配额为什么这样调、各路贡献和延迟见 `reports/v3/ws5-retrieval.md`。
- 粗排（`src/mmrr/v3/prerank/`）：分数 = a·⟨short, e_i⟩ + MLP([short⊙e_i，各路 log(1+名次) 和是否召回，log(1+train_freq)])，MLP 两层宽 64，e_i 是用户模型输出侧物品向量。先用目标交叉熵训练；`distill_from=ranker` 在 WS6 发布训练池精排分数后加 listwise KL 蒸馏。

## 交叉拟合（防泄漏）

第 k 折训练用户的候选只用：第 k 折用户模型、WS3 第 k 折对齐向量和语义 ID、`train_freq_fold{k}`、去掉第 k 折用户后重建的行为图。验证集用 full 版本。粗排同样 5 折：`model_fold{k}.pt` 没见过第 k 折用户，只给第 k 折的池打分；`model_full.pt` 用于验证、测试和服务。测试集不在这里生成（WS9）。

## 运行

```bash
source scripts/v3/setup_env.sh
python scripts/pipeline.py v3-prepare-queries

# 验证池（含逐路去一路消融）+ 单线程延迟（200 名用户、15 条预热）+ 同机 V2 三路对照
python scripts/pipeline.py v3-retrieve --run-id ws5-pool-v1 --splits val --bench 200 --bench-v2
# 训练池：每折一个进程即可并行（单进程约 110 请求/秒）
for f in 0 1 2 3 4; do OMP_NUM_THREADS=1 python scripts/pipeline.py v3-retrieve --run-id ws5-pool-v1 \
  --splits train --folds $f --threads 1 & done; wait
python scripts/pipeline.py v3-retrieve --run-id ws5-pool-v1 --splits none --finalize --record --publish pool_v1

# 粗排：full + 5 个交叉拟合模型，验证集前 200
python scripts/pipeline.py v3-prerank --run-id ws5-prerank-v1 --pool $MMRR_SHARED_ROOT/artifacts/ws5/pool_v1 \
  --record --publish prerank_v1

# 用 WS6 精排蒸馏粗排（纯 listwise KL；--teacher 目录里要有 teacher/train/fold{k}_scores.npz 和 teacher/val/scores.npz）
python scripts/pipeline.py v3-prerank --run-id ws5-prerank-v2-s2025 --pool $MMRR_SHARED_ROOT/artifacts/ws5/pool_v2_s2025 \
  --user-model $MMRR_SHARED_ROOT/artifacts/ws4/user_model_ws3_v2_s2025 --teacher $MMRR_SHARED_ROOT/artifacts/ws6/ranker_v2_s2025 \
  --set distill_from='"ranker"' --set ce_weight=0.0 --record --publish prerank_v2_s2025

# 已有粗排在精排上的保留率（不训练）；--set keep=100 看更小的保留数
python scripts/pipeline.py v3-prerank --run-id ws5-prerank-eval --pool <pool> --user-model <user model> \
  --evaluate $MMRR_SHARED_ROOT/artifacts/ws5/prerank_v2_s2025 --ranker-val <ws6 ranker artifact>

# 配额调参（每路 ≤3 档，坐标搜索，目标为固定粗排下的前 200 Recall）
python scripts/pipeline.py v3-retrieval-tune --run-id ws5-tune --prerank-model \
  $MMRR_OUTPUT_ROOT/v3/prerank/ws5-prerank-v1/model_full.pt

# 配额的端到端复核：召回 → 合并 → 粗排前 200 → 精排，HR@10 与配对检验
python scripts/pipeline.py v3-retrieval-e2e --run-id ws5-e2e --settings '[{"seq":500,"multi":20,"cf":25,"cluster":50,"cold":25,"explore":10}, {"seq":650}]' \
  --prerank <prerank>/model_full.pt --ranker '{"factory": "mmrr.v3.ranker.scoring:factory", "path": "shared:artifacts/ws6/<ranker>"}'
```

- 用户模型默认读 `configs/v3/retrieval.json` 的 `user_model.artifact`（共享区 `artifacts/` 下），`--user-model` / `--user-model-kind {ws4,v2_tower}` 可覆盖；`v2_tower` 是 WS4 发布前的替身（目录里放 `full/`、`fold{k}/` 的 V2 双塔 checkpoint 和 index）。
- `--set key.sub=json` 覆盖召回配置，例如 `--set quotas.cf=100`、`--set 'cold.sources={"aligned_v1":1,"text_clip":0.5}'`。同一个 run id 第一次运行会把配置钉在 `run_config.json`，换配置要换 run id。
- 训练池每折写完才落盘（`train/fold{k}.npz` + `fold{k}.json`），已完成的折再次运行会直接跳过。

## 产物

`artifacts/ws5/pool_v<n>/`（本机 `$MMRR_OUTPUT_ROOT/v3/retrieval/<run_id>/`）：

| 文件 | 内容 |
|---|---|
| `val/candidates.jsonl` | 每个验证请求一行 `contracts.candidate_row`：`query_id`、`user`、`history`、`target`、`candidates`（加权 RRF 序；pool_v1 为等权 RRF）、`scores`（RRF 分数）、`target_rank`、`route_scores`、`route_ranks`、`pool_version` |
| `val/ranks.jsonl`、`val/metrics.json` | 目标在池中的名次；召回指标（合并池、seq 各截断、逐路命中 / 独家命中 / 与 seq 重叠 / 去掉该路后的池 Recall、按目标训练频次分组） |
| `train/fold{k}.npz` | 第 k 折训练请求中「目标在池中」的那部分（压缩 npz，字段见 `retrieval/pool.py` 文档串）：`query_id`、`user`、`target`、`target_rank`、`n_candidates`、`candidates (n,P)`、`scores (n,P)`、`route_ranks (n,R,P)`（0 = 未召回）、`route_scores (n,R,P)`（NaN = 未召回） |
| `train/summary_fold{k}.parquet` | 第 k 折全部训练请求：`target_rank`（不在池中为空）、`pool_size`、各路 `hit_<route>` |
| `meta.json` | 配置与哈希、路线顺序 `routes`、每折统计、验证集指标 |

读取：

```python
from mmrr.v3 import paths
from mmrr.v3.contracts import read_rows, validate_candidate_row, verify_published
from mmrr.v3.retrieval.pool import iter_train_rows, load_train_fold

pool = paths.artifact_dir("WS5", "pool_v1"); verify_published(pool)
val_rows = list(read_rows(pool / "val" / "candidates.jsonl", validate_candidate_row))
arrays = load_train_fold(pool, fold=0)          # numpy 数组，按分片读控制内存
rows = iter_train_rows(pool, 0, histories)      # 或逐行还原成契约行（histories: query_id -> history）
```

训练池里没有重复存历史：按 `query_id` 连接 `queries/train.parquet`。

`artifacts/ws5/prerank_v<n>/`：`model_full.pt`、`model_fold{k}.pt`、`val/scores.jsonl`（每请求前 200，`contracts.validate_score_row`）、`val/ranks.jsonl`、`train/fold{k}_scores.npz`（交叉拟合分数，`(n,P)` float16，与池里 `train/fold{k}.npz` 的 `candidates` 逐位对齐，padding 为 NaN）、`metrics.json`、`meta.json`。
