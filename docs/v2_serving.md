# V2 组合推荐与列表重排

`recommend-v2` 以原始视频 ID 接收最近五次观看，按从旧到新的顺序输入。返回前 K 个视频 ID、实际模型版本、降级原因、列表变动和阶段耗时。每个请求依次完成多路候选融合、排序和列表处理。同一进程可复用已加载的索引、行为图和模型。

- 召回双塔与向量索引需要成对使用。索引不可用或该路请求失败时，内容、共现、顺序转移三路继续召回。候选不足时，按训练热度补量并过滤历史。
- DIN 不可用时，使用配置的 LightGBM 给当次候选打分。两个排序器均不可用时，返回 RRF 顺序。空历史或历史全为未知 ID 时走训练热度。
- 列表始终去除重复 ID。传入 `--near-duplicate-threshold` 后，按 CLIP 标题和封面融合向量的余弦相似度，在设定窗口内优先选择较少重复的视频。候选不足会回补延后的近重复视频，输出包含变动的原名次、新名次和原因。

## 已冻结的配置

验证集选定三路召回、Top‑400 和 E2 DIN。DIN 使用双塔分数、名次等排序特征。这个配置仍使用原 CLIP 缓存和 E2 的 `towers` 目录。复现 E4 对照和查看正式测试记录见 [V2 E4 验证报告](../reports/retrieval/v2-e4-validation.md)。

```powershell
$cache = '<CLIP cache>/clip-vit-b32/microlens'
$e2 = 'outputs/v2/e2-2025'
$lgb = 'outputs/stage4/budget/ranker400'
python scripts/pipeline.py recommend-v2 --cache $cache --retriever v2-hybrid --interest-ranker "$e2/models/din-tower" --towers "$e2/towers" --lightgbm $lgb --history 3176 16351 17865 17698
```

## 单请求演示

从仓库根目录运行，沿用 E1 的 CLIP 缓存和数据根目录。以下配置使用 E3 分折四路训练后的 DIN，以及与训练路线匹配的两轮全量双塔。`--towers` 指向 DIN 特征双塔的集合，`--two-tower` 与 `--video-embeddings` 指向在线召回所用双塔和向量索引。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$cache = '<CLIP cache>/clip-vit-b32/microlens'
$e2 = 'outputs/v2/e2-2025'
$e3 = 'outputs/v2/e3-2025'
$lgb = 'outputs/stage4/budget/ranker400'
$serving = @('--cache', $cache, '--v2-config', 'configs/v2/e2_tower.json',
             '--two-tower', "$e2/towers/full/checkpoint", '--video-embeddings', "$e2/towers/full/index",
             '--interest-ranker', "$e3/models/din-four-route", '--towers', "$e2/towers", '--lightgbm', $lgb)
$history = @(3176, 16351, 17865, 17698)
python scripts/pipeline.py recommend-v2 @serving --request-id demo --history @history
python scripts/pipeline.py recommend-v2 @serving --request-id empty-history
python scripts/pipeline.py benchmark-v2 @serving --users 200 --warmup 15 --output "$e3/benchmark/combined.json"
```

## 复现组合实验

复用 [M2 的五折双塔](v2_ranking.md)。带 `--retrieval-towers` 的 `prepare-interest-training` 用每折专属双塔生成第四路候选，并记录该折模型哈希。候选池和 LightGBM 一样保持自然生成，排序训练统计只使用真实目标已入池的查询。

```powershell
$clipTrain = 'outputs/stage4/budget/train400.jsonl'
$matched = "$e3/retrieval/matched400.jsonl"
python scripts/pipeline.py prepare-interest-training --cache $cache --clip-manifest $clipTrain --retrieval-towers "$e2/towers" --output "$e3/training"
python scripts/pipeline.py fit-interest-ranker --cache $cache --training "$e3/training" --towers "$e2/towers" --threads 3 --output "$e3/models/din-four-route"
python scripts/pipeline.py candidates --split val --retriever hybrid-two-tower --v2-config configs/v2/e2_tower.json --cache $cache --two-tower "$e2/towers/full/checkpoint" --video-embeddings "$e2/towers/full/index" --k 400 --output $matched
python scripts/pipeline.py rank --cache $cache --manifest $matched --ranker-type interest --ranker "$e3/models/din-four-route" --towers "$e2/towers" --output "$e3/ranking/matched-din-retrained"
python scripts/pipeline.py rerank-slate --cache $cache --manifest $matched --scores "$e3/ranking/matched-din-retrained/scores.jsonl" --near-duplicate-threshold 0.95 --output "$e3/ranking/matched-slate"
python scripts/pipeline.py evaluate --manifest $matched --scores "$e3/ranking/matched-slate/scores.jsonl" --output "$e3/eval/matched-slate"
```

`benchmark-v2` 按固定种子抽样计时，包含召回、排序、列表和整条请求链路。`rerank-slate` 的 sidecar 记录列表处理前后的目录覆盖、平均两两相似度及上游评分哈希。列表产物的 `scores` 表示最终名次的倒数，可按哈希回查模型原分数。
