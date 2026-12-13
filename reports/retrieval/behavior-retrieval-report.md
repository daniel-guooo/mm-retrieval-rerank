# MicroLens 行为召回实验

在同一批 5,000 名验证用户、19,220 个视频、每人 100 个候选的条件下，三路融合的 Recall@100 从 CLIP 的 9.98% 提高到 15.72%（与 Qwen 原实验相同的 18,000 名训练用户）和 17.46%（全部 40,000 名训练用户）。排序直接使用召回分数。验证集之外的表现待独立测试确认。

## 设置

- **CLIP** 复用上一阶段的自然验证清单 `val_interest_max_last_025_a0p5_top100.jsonl`。该清单的向量哈希与 AWS 归档向量不同，因此主对照直接复用已保存的 CLIP 名次。归档向量用于另一次 12 人的实时计算候选试跑。
- **共现** 每名训练用户对同一序列内的每个不同物品对贡献一次计数。**顺序转移** 对之后第 1、2、3 条交互分别加权 1、1/2、1/3。查询时用最近五条以内的历史，按每旧一条乘 0.8 衰减。行为分数按源、目标视频训练用户频数的几何平均数归一化。单路不足 100 项时，按训练热度补足。
- **三路融合** 先取各路前 100 项，再按加权 RRF 合并去重。CLIP、共现、顺序转移权重为 1、1、2，平滑常数为 60，相同分数按视频 ID 升序排列。清单保留每个最终候选在各路的名次和分数。
- **训练集合** 匹配归档训练清单中的 18,000 名用户，或使用完整的 40,000 名训练用户，两组都使用各自的完整训练序列。数据没有逐次时间戳，顺序转移沿用 TSV 中保存的顺序。验证目标只用于评估。

## 全部验证用户

| 召回器 | 行为训练用户 | Recall@100 | HR@10 | NDCG@10 | 相对 CLIP 新增命中 | 相对 CLIP 丢失命中 |
|---|---:|---:|---:|---:|---:|---:|
| CLIP | — | 9.98% | 3.02% | 0.01607 | — | — |
| 共现 | 18,000 | 12.80% | 4.28% | 0.02282 | 385 | 244 |
| 顺序转移 | 18,000 | 14.24% | 5.90% | 0.03452 | 470 | 257 |
| 三路融合 | 18,000 | **15.72%** | **7.02%** | **0.04045** | 444 | 157 |
| 共现 | 40,000 | 15.54% | 5.60% | 0.02837 | 491 | 213 |
| 顺序转移 | 40,000 | 16.52% | 7.20% | 0.04160 | 555 | 228 |
| 三路融合 | 40,000 | **17.46%** | **8.02%** | **0.04561** | 522 | 148 |

按用户配对 bootstrap（2,000 次，seed 2025），18k 和 40k 三路融合相对 CLIP 的 Recall@100 分别增加 5.74 个百分点（95% CI 4.78–6.68）和 7.48 个百分点（95% CI 6.48–8.46）。40k 三路融合的 Recall@20 为 10.88%，可作为轻量排序器筛选前 20 项的对照。

## 按历史长度和目标频次分组

下表均为 Recall@100。目标频次固定用完整 `train.tsv` 的交互次数统计，便于在各训练预算间直接比较。

| 分组 | 验证用户 | CLIP | 三路 18k | 三路 40k |
|---|---:|---:|---:|---:|
| 历史 4 条 | 2,032 | 9.45% | 14.03% | 15.06% |
| 历史 5 条 | 2,968 | 10.34% | 16.88% | 19.10% |
| 目标在训练中出现 0 次 | 23 | 4.35% | 4.35% | 0.00% |
| 目标在训练中出现 1–10 次 | 880 | 10.57% | 8.86% | 10.80% |
| 目标在训练中出现 11–100 次 | 3,903 | 9.45% | 15.24% | 17.01% |
| 目标在训练中出现 101 次及以上 | 194 | 18.56% | 57.73% | 58.76% |

收益集中在训练中出现较多的视频。完全冷启动只有 23 名用户，CLIP 命中 1 条，三路 40k 命中 0 条，这个分组的样本量限制了结论。

## 复现命令

从仓库根目录运行。设置 `MMRR_DATA_ROOT` 为已解压的 `data` 目录，环境需能导入 `mmrr` 和 NumPy。以下使用 AWS 归档中的目录 ID 与训练清单。将 `$out` 指向一个新的目录可重复运行。

```powershell
$archive = 'mmrr-aws-20261204_045227/outputs'
$cache = "$archive/emb/clip-vit-b32/microlens"
$train = "$archive/final/train.jsonl"
$clip = 'manifests/microlens/val_interest_max_last_025_a0p5_top100.jsonl'
$out = 'outputs/behavior_retrieval'

python scripts/pipeline.py evaluate --manifest $clip --popularity --catalog-size 19220 --output "$out/clip"
foreach ($budget in @('18k', '40k')) {
    foreach ($route in @('covisit', 'transition', 'hybrid')) {
        $extra = @()
        if ($budget -eq '18k') { $extra += @('--behavior-train-manifest', $train) }
        if ($route -eq 'hybrid') { $extra += @('--clip-manifest', $clip) }
        $label = "$($route)_$budget"
        $manifest = "$out/$label.jsonl"
        python scripts/pipeline.py candidates --split val --cache $cache --retriever $route --output $manifest @extra
        python scripts/pipeline.py evaluate --manifest $manifest --popularity --output "$out/$label"
        python scripts/pipeline.py compare --baseline "$out/clip/ranks.jsonl" --variant "$out/$label/ranks.jsonl" `
            --different-candidates --output "$out/$label/paired_vs_clip.json"
    }
}
```

每组包含候选清单与来源哈希、`metrics.json`、逐用户 `ranks.jsonl` 和配对区间。六份候选清单均已核验，每份包含 5,000 名用户，每人有 100 个不同的目录视频，且排除输入历史。
