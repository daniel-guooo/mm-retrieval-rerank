# V2 候选感知排序运行手册

E2 使用 V1 三路自然 Top‑400 候选做固定池排序对照。LightGBM 和 DIN 复用相同的训练用户、五折规则与评估候选。每折从其余训练用户重建共现、顺序转移和热度。按原始候选顺序保存完整分组，训练时使用自然命中的目标及同组其余候选。漏召回查询计入训练组统计，验证时按前十未命中计分。

DIN 对每个候选计算它和历史各条视频的交互，按候选相关权重聚合历史。两种目标都可运行。`listwise` 在一个查询的所有候选上做 softmax，`pairwise` 用组中真实目标分别和其余候选比较。结构化特征复用 V1 分数、名次、热度和媒体相似度。网络另用冻结的 CLIP 融合向量，经 48 维 PCA 和可训练的投影进入注意力。缺失的路线特征保留独立标记。

## 训练与评分

从仓库根目录运行。复用 [V2 召回环境](v2_retrieval.md) 和 E1 的 CLIP 缓存。以下示例使用上轮预算实验中保留的 Top‑400 清单和 LightGBM 模型。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$cache = '<CLIP cache>/clip-vit-b32/microlens'
$budget = 'outputs/stage4/budget'
$train = "$budget/train400.jsonl"
$val = "$budget/hybrid400/candidates.jsonl"
$clipVal = 'outputs/v2/e1-2025/retrieval/clip400.jsonl'
$out = 'outputs/v2/e2-2025'

python scripts/pipeline.py prepare-interest-training --cache $cache --clip-manifest $train --output "$out/training"
foreach ($objective in @('listwise', 'pairwise')) {
    $name = "din-$objective"
    python scripts/pipeline.py fit-interest-ranker --cache $cache --training "$out/training" --objective $objective --output "$out/models/$name"
    python scripts/pipeline.py rank --cache $cache --manifest $val --ranker-type interest --ranker "$out/models/$name" --output "$out/ranking/$name"
}
python scripts/pipeline.py rank --cache $cache --manifest $val --ranker "$budget/ranker400" --output "$out/ranking/lightgbm"
```

## 双塔结构化特征消融

双塔只给原候选清单打分。每个训练查询使用排除自身用户折的模型，验证和测试使用相同配置下全训练集拟合的模型。排序器只接收候选组内标准化的余弦分数、名次分位及缺失标记。

```powershell
foreach ($name in @('full', '1', '2', '3', '4', '5')) {
    $extra = @()
    if ($name -ne 'full') { $extra = @('--holdout-fold', $name) }
    $tower = "$out/towers/$name"
    python scripts/pipeline.py fit-two-tower --config configs/v2/e2_tower.json --cache $cache --output "$tower/checkpoint" @extra
    python scripts/pipeline.py export-video-embeddings --cache $cache --two-tower "$tower/checkpoint" --output "$tower/index"
}
python scripts/pipeline.py fit-interest-ranker --cache $cache --training "$out/training" --towers "$out/towers" --output "$out/models/din-tower"
python scripts/pipeline.py rank --cache $cache --manifest $val --ranker-type interest --ranker "$out/models/din-tower" --towers "$out/towers" --output "$out/ranking/din-tower"
```

## 配对评估

```powershell
foreach ($name in @('lightgbm', 'din-listwise', 'din-pairwise', 'din-tower')) {
    python scripts/pipeline.py evaluate --manifest $val --scores "$out/ranking/$name/scores.jsonl" --reference-content $clipVal --popularity --output "$out/eval/$name"
    if ($name -ne 'lightgbm') {
        python scripts/pipeline.py compare --baseline "$out/eval/lightgbm/ranks.jsonl" --variant "$out/eval/$name/ranks.jsonl" --ranking-k 10 --output "$out/eval/$name/paired.json"
    }
}
```

`paired.json` 记录 bootstrap 置信区间、原前十保留数、新晋前十数，以及按原始候选名次 1–100 和 101–400 划分的结果。`scores.meta.json` 记录候选清单和模型哈希、单查询排序延迟，默认在五条预热后抽取 200 条查询计时。
