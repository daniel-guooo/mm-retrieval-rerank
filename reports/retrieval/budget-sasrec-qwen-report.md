# MicroLens 候选扩容、SASRec 与 Qwen 增量实验

三路召回把候选预算从 100 扩到 400 后，Recall 从 17.46% 提到 29.30%，净多召回 592 个目标。使用各预算对应的 LightGBM 后，HR@10 从 10.16% 变为 10.10%，NDCG@10 从 0.06125 变为 0.06142。继续改善排序，才能利用新增候选。

## 召回与排序

同一批 5,000 名验证用户，每路先取相同预算的候选，再进行 RRF。四路方案给 SASRec 的 RRF 权重为 1，原有 CLIP、共现和顺序转移的权重仍为 1、1、2。各预算都用同一份缓存现场计算 CLIP 名次，因此 K=100 的排序比历史冻结清单有极少量变化。

固定模型对照把 K=100 训练的 LightGBM 应用到各预算。匹配预算对照使用同一批 18,000 个训练查询和五折数据为 K=200、400 各训练一个 LightGBM，三路和四路共享同一预算下的模型。SASRec 影响候选、RRF 分数与名次。

| 路线 | K | 召回命中 | Recall@K | 固定模型 HR@10 | 固定模型 NDCG@10 | 匹配预算 HR@10 | 匹配预算 NDCG@10 | CPU P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 三路 | 100 | 873 | 17.46% | 10.16% | 0.06125 | 10.16% | 0.06125 | 8.196 ms |
| 三路 | 200 | 1,127 | 22.54% | 10.14% | 0.06075 | 10.14% | 0.06141 | 9.136 ms |
| 三路 | 400 | 1,465 | 29.30% | 10.20% | 0.06050 | 10.10% | 0.06142 | 10.731 ms |
| 加 SASRec | 100 | 859 | 17.18% | 10.24% | 0.06136 | 10.24% | 0.06136 | 11.823 ms |
| 加 SASRec | 200 | 1,107 | 22.14% | 10.08% | 0.06068 | 10.14% | 0.06144 | 11.301 ms |
| 加 SASRec | 400 | 1,436 | 28.72% | 10.12% | 0.06046 | 10.02% | 0.06145 | 17.096 ms |

三路 K=400 相对三路 K=100 的匹配预算结果，配对 HR@10 差值 −0.06 个百分点（95% CI −0.46 至 0.34），NDCG@10 差值 +0.00017（−0.00169 至 0.00207）。SASRec 使用完整训练集，共 248,116 个相邻观看转移，训练三轮，每轮使用最长 5 步的因果上下文。单路 SASRec 的 Recall@100/200/400 为 4.24% / 7.68% / 13.06%。

CPU P95 来自同一台笔记本、15 次预热和相同的 200 个抽样用户，计时覆盖内存中的召回、RRF、特征计算及匹配预算 LightGBM 排序。服务框架开销和模型加载另计。

## Qwen 分数融合

在原 LightGBM Top‑20 上，用既有 Qwen SFT 分数回放名次融合。权重网格为 0、0.1、0.2、0.3、0.5、1。验证 NDCG@10 选到权重 0.2。HR@10 达到 10.38%，NDCG@10 为 0.06197。相对 LightGBM 的 NDCG@10 差值为 +0.00078（配对 95% CI −0.00064 至 +0.00212）。这是同一验证集上的探索。

## GPU 微调候选

按训练用户做五折。给外层留出用户生成 shortlist 时，使用其他 32,000 名用户计算行为图并训练排序器。每个外层排序器的训练特征再通过内层三折生成。来自 18,000 个查询的 2,217 个自然命中组成 6,651 个训练对，每人各有一个前十负例、一个第 11–20 名负例和一个目录随机负例。所有负样本均排除该用户已观测视频。

两个目标从同一个 SFT adapter 出发，在同一份训练对和同一份验证候选上比较。GPU 试跑、正式训练、分片续跑和结果抓取见 [EC2 运行手册](../../docs/qwen_shortlist_aws.md)。

## 复现命令

从仓库根目录运行。需要前两阶段的 CLIP 缓存、Top‑100 LightGBM 和已解压的 `MMRR_DATA_ROOT`。用同一个 CPU 线程设置运行各个延迟对照。

```powershell
$archive = 'mmrr-aws-20261204_045227/outputs'
$cache = "$archive/emb/clip-vit-b32/microlens"
$out = 'outputs/stage4-repro'
$old = 'outputs/behavior_ranker/model'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

python scripts/pipeline.py fit-sequence --cache $cache --output "$out/sequence"
python scripts/pipeline.py candidates --split train --cache $cache --k 400 --max-users 18000 --output "$out/train400.jsonl"
foreach ($k in @(100,200,400)) {
    $matched = $old
    if ($k -gt 100) {
        $matched = "$out/ranker$k"
        python scripts/pipeline.py fit-ranker --cache $cache --clip-manifest "$out/train400.jsonl" --training-k $k --output $matched
    }
    foreach ($name in @('hybrid','sasrec')) {
        $extra = @()
        if ($name -eq 'sasrec') { $extra += @('--sequence-model',"$out/sequence") }
        $run = "$out/$name$k"
        python scripts/pipeline.py candidates --split val --retriever hybrid --cache $cache --k $k --output "$run/candidates.jsonl" @extra
        python scripts/pipeline.py rank --cache $cache --manifest "$run/candidates.jsonl" --ranker $old --allow-larger-budget --output "$run/frozen"
        python scripts/pipeline.py evaluate --manifest "$run/candidates.jsonl" --scores "$run/frozen/scores.jsonl" --output "$run/evaluation"
        if ($k -gt 100) {
            python scripts/pipeline.py rank --cache $cache --manifest "$run/candidates.jsonl" --ranker $matched --output "$run/matched"
            python scripts/pipeline.py evaluate --manifest "$run/candidates.jsonl" --scores "$run/matched/scores.jsonl" --output "$run/matched_evaluation"
        }
        python scripts/pipeline.py benchmark-hybrid --cache $cache --ranker $matched --k $k --users 200 --warmup 15 --output "$run/latency.json" @extra
    }
}
python scripts/pipeline.py prepare-shortlist-training --cache $cache --clip-manifest "$archive/final/train.jsonl" --output "$out/training"
```

Qwen 融合对应 `pipeline.py fuse --manifest <原 Top20> --scores <已导出的 scores.jsonl> --weights 0 .1 .2 .3 .5 1 --output <新文件>`。固定权重对照用 `--weight 0.2`。
