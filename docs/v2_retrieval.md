# V2 双塔召回运行手册

M1 使用 MicroLens 官方 `train.tsv` 生成多前缀训练样本。`prepare-prefixes` 导出的 `prefix_end` 是 target 在原序列中的从零开始的下标。`fold` 从 1 开始，同一用户的所有查询进入同一折。E1 的双塔和行为索引使用完整训练集。分折的召回模型和候选清单用于后续排序训练。

## 准备环境

从仓库根目录运行。Python 环境需要 PyTorch、NumPy、Pillow 和 LightGBM。将 `MMRR_DATA_ROOT` 指向含 `microlens/` 的目录，使用与 LightGBM 基线相同的 frozen CLIP 缓存。M1 通过缓存读取媒体特征，CPU 训练和验证只需要 MicroLens 的训练、验证 TSV 以及标题 CSV。

```powershell
python -m pip install -e '.[ranker]'
$env:MMRR_DATA_ROOT = '<data root>'
$env:MMRR_OUTPUT_ROOT = '<output root>'
$cache = '<CLIP cache>/clip-vit-b32/microlens'
$lightgbm = '<frozen V1 ranker directory>'
$out = "$env:MMRR_OUTPUT_ROOT/v2/e1-2025"
$config = 'configs/v2/e1.json'
$tower = "$out/retrieval/tower"
$video = "$out/features/video"

python scripts/pipeline.py prepare-prefixes --config $config --output "$out/data"
python scripts/pipeline.py fit-two-tower --config $config --cache $cache --threads 4 --output $tower
python scripts/pipeline.py export-video-embeddings --cache $cache --two-tower $tower --output $video
```

`model.features` 可设为 `multimodal`、`content` 或 `id`。`model.id_dropout` 用于多模态训练时屏蔽有可用内容的视频 ID。更改训练配置时使用新的输出目录。候选生成会核对模型、视频索引、CLIP 缓存和训练数据的 SHA-256。

## 运行 E1 验证对照

同一预算下比较 `v2-hybrid`（CLIP、共现、转移）、`two-tower`（双塔）和 `hybrid-two-tower`（四路 RRF）。三组使用同一个 LightGBM 模型和同一份官方验证分割。双塔单路在无有效用户向量或结果不足时按训练热度补量，其余路线也按相同规则补量。清单记录各路原始分数、名次和实际补量情况。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$clip = "$out/retrieval/clip400.jsonl"

function Invoke-Pipeline {
    python scripts/pipeline.py @args
    if ($LASTEXITCODE -ne 0) { throw "pipeline failed: $args" }
}

Invoke-Pipeline candidates --split val --retriever clip --cache $cache --k 400 --output $clip
foreach ($k in (Get-Content $config -Raw | ConvertFrom-Json).retrieval.budgets) {
    foreach ($mode in @('v2-hybrid', 'two-tower', 'hybrid-two-tower')) {
        $name = "$mode-$k"
        $candidate = "$out/retrieval/$name/candidates.jsonl"
        $scores = "$out/ranking/$name"
        $eval = "$out/eval/$name"
        $artifacts = @()
        if ($mode -ne 'v2-hybrid') {
            $artifacts = @('--two-tower', $tower, '--video-embeddings', $video)
        }
        Invoke-Pipeline candidates --split val --retriever $mode --v2-config $config --cache $cache --k $k --benchmark-users 200 --output $candidate @artifacts
        Invoke-Pipeline rank --cache $cache --manifest $candidate --ranker $lightgbm --allow-larger-budget --output $scores
        Invoke-Pipeline evaluate --manifest $candidate --scores "$scores/scores.jsonl" --reference-content $clip --popularity --output $eval
        if ($mode -ne 'v2-hybrid') {
            Invoke-Pipeline compare --different-candidates --baseline "$out/eval/v2-hybrid-$k/ranks.jsonl" --variant "$eval/ranks.jsonl" --output "$eval/paired.json"
        }
    }
}
```

从 `eval/<mode>-<k>/metrics.json` 读取全用户的 Recall、HR、NDCG 和分组指标，从 `paired.json` 读取同用户的 bootstrap 置信区间和新增、丢失命中数。低频桶按训练交互次数定义，内容分组使用固定的 CLIP Top‑400。`retrieval/<mode>-<k>/candidates.meta.json` 和 `ranking/<mode>-<k>/scores.meta.json` 分别记录预热后的单查询召回和排序延迟。
