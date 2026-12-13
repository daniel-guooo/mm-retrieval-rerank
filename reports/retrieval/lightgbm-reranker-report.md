# MicroLens LightGBM 排序实验

在相同的 5,000 名验证用户和相同的三路 Top‑100 候选上，LightGBM 把 NDCG@10 从 0.04561 提高到 0.06119，把 HR@10 从 8.02% 提高到 10.14%。两个方法的候选 Recall@100 均为 17.46%。独立测试留到完整排序方案确定后运行。

## 训练方法

- 复用上一阶段训练归档中的 18,000 名用户和他们的 CLIP Top‑100。把完整的 40,000 名训练用户以 seed 2025 分为五折。生成某折的共现、顺序转移和频次特征时，只用其余四折的 32,000 名用户。验证候选使用完整训练集生成。
- 用自然候选训练。3,119 个查询的 Top‑100 命中真实下一条视频，可形成组内正负对，共 311,900 个候选。有正例的组含一个正例和 99 个未观测候选。验证时以全部 5,000 人为分母，漏召回计零。
- 模型使用 LightGBM 4.7.0 的 LambdaRank，120 轮，学习率 0.05，15 叶，截断 23。15 项特征覆盖三路分数和名次、RRF 分数和名次、训练热度、当前历史长度、最后一次转移强度，以及标题、封面与最后一条和最相似历史项的相似度。路由未返回候选时，保留缺失值。超参数在运行前固定。
- 验证中复用阶段 1 保存的 CLIP 名次和分数。新增的标题、封面相似度由 AWS 归档向量计算。两份 CLIP 向量产物的哈希见上一阶段报告，候选清单在本次对照中相同。 [行为召回实验](behavior-retrieval-report.md)

## 排序效果

| 方法 | NDCG@10 | HR@10 | HR@20 | HR@50 |
|---|---:|---:|---:|---:|
| 三路 RRF | 0.04561 | 8.02%（401） | 10.88%（544） | 14.44%（722） |
| 三路 + LightGBM | 0.06119 | 10.14%（507） | 12.96%（648） | 15.92%（796） |

按用户配对 bootstrap（2,000 次，seed 2025），HR@10 增加 2.12 个百分点（95% CI 1.58 至 2.64），NDCG@10 增加 0.01557（95% CI 0.01228 至 0.01885）。HR@20 增加 2.08 个百分点（95% CI 1.60 至 2.58）。

全部 Top‑100 共命中 873 个真实目标。RRF 前 20 保留其中 544 个（62.31%），LightGBM 前 20 保留 648 个（74.23%）。LightGBM 前 50 保留 796 个（91.18%）。已导出 5,000 人的 Top‑20、Top‑50 清单。两份清单的前十排名都与完整 LightGBM 排名一致，可作为 Qwen 同候选对照的基线。

历史长度为 4 的验证用户，HR@10 从 6.64% 升到 8.71%（2,032 人）。历史长度为 5 的用户，HR@10 从 8.96% 升到 11.12%（2,968 人）。

## CPU 实测

五折候选及特征生成 18.66 秒，LightGBM 拟合 1.13 秒。模型、向量和行为索引已加载时，预热 5 次后对 200 个单请求计时，包含给 100 个候选构造特征、单线程打分和排序，P50 为 **0.87 ms**，P95 为 **1.73 ms**。三路召回、加载和序列化延迟另计。

## 复现

从仓库根目录运行。先设 `MMRR_DATA_ROOT` 并完成 [阶段 1 的候选生成](behavior-retrieval-report.md)。环境需要 LightGBM，若尚未安装可执行 `python -m pip install -e '.[ranker]'`。重跑时为 `$out` 选择一个新目录。

```powershell
$archive = 'mmrr-aws-20261204_045227/outputs'
$cache = "$archive/emb/clip-vit-b32/microlens"
$train = "$archive/final/train.jsonl"
$val = 'outputs/behavior_retrieval/hybrid_40k.jsonl'
$out = 'outputs/behavior_ranker'

python scripts/pipeline.py fit-ranker --cache $cache --clip-manifest $train --output "$out/model"
python scripts/pipeline.py rank --cache $cache --manifest $val --ranker "$out/model" --output "$out/scoring"
python scripts/pipeline.py evaluate --manifest $val --popularity --output "$out/rrf"
python scripts/pipeline.py evaluate --manifest $val --scores "$out/scoring/scores.jsonl" --popularity --output "$out/lightgbm"
python scripts/pipeline.py compare --baseline "$out/rrf/ranks.jsonl" --variant "$out/lightgbm/ranks.jsonl" `
    --ranking-k 20 --output "$out/paired.json"
foreach ($k in @(20, 50)) {
    python scripts/pipeline.py shortlist --manifest $val --scores "$out/scoring/scores.jsonl" `
        --k $k --output "$out/top$k.jsonl"
}
```

模型、候选清单与评分都有 SHA‑256 记录。训练预算、折内命中数与特征列表见 `model/ranker.json`，延迟见 `scoring/scores.meta.json`，配对区间见 `paired.json`。
