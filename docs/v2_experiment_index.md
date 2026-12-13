# V2 复现与冻结产物索引

冻结配置在 MicroLens 官方验证集上选择三路 Top‑400 召回和 E2 DIN。排序器读取双塔分数与名次特征，列表使用原排序顺序。官方 test 的 5,000 名用户中，Recall@400 为 30.48%，HR@10 为 11.64%，NDCG@10 为 0.07199。官方测试协议、对照结果和置信区间见 [E4 验证报告](../reports/retrieval/v2-e4-validation.md)。

## 从数据到演示

1. 将 `MMRR_DATA_ROOT` 指向包含 `microlens/` 的目录，准备官方训练、验证、测试 TSV、标题 CSV 和封面。沿用同一份 CLIP ViT‑B/32 缓存，以 `item_ids.npy` 锁定行顺序。工作区已有的 CLIP 缓存在 `mmrr-aws-20261204_045227/outputs/emb/clip-vit-b32/microlens/`。安装与产数据入口参见 [数据接口](interfaces.md) 和 [数据加载](data_loading.md)。
2. 运行 `prepare-prefixes`、`fit-two-tower` 和 `export-video-embeddings` 复现 E1。按 E2 运行手册，用同一份 CLIP 缓存生成训练 Top‑400，再用全训练集与五个留出折分别训练双塔。采用官方分割，历史最长 5 条。 [E1 运行手册](v2_retrieval.md) · [E1 结果](../reports/retrieval/v2-e1-validation.md)
3. 用 `prepare-interest-training` 建立五折的自然命中组，`fit-interest-ranker` 训练含双塔特征的 DIN。`rank` 对固定 Top‑400 打分，`evaluate` 和 `compare` 输出全用户结果及配对区间。 [E2 运行手册](v2_ranking.md) · [E2 结果](../reports/retrieval/v2-e2-validation.md)
4. 四路重训、列表和封面语义均有独立实验。用冻结的三路召回和 E2 DIN 运行 `recommend-v2` 可直接复现单请求。官方 test 的候选、排序、指标、单请求示例与配置记录保存在 `outputs/v2/e4-2025/test/`。 [E3 结果](../reports/retrieval/v2-e3-validation.md) · [E4 运行手册](v2_cover_features.md) · [单请求命令](v2_serving.md#已冻结的配置)

需要从原始数据重建缓存和两份 E2 候选时，在已安装 `requirements-final.txt` 的环境中运行以下命令。复算冻结权重时，使用表中的原缓存和候选文件进行哈希校验。

```bash
export MMRR_DATA_ROOT='/path/to/extracted/data'
CACHE=outputs/rebuild-v2/clip
python scripts/encode_items.py --dataset microlens --metadata-only \
  --revision 3d74acf9a28ec6778dd7b7530c4a0e4acb030923 --output "$CACHE"
python scripts/pipeline.py candidates --split train --retriever clip --cache "$CACHE" \
  --k 400 --max-users 18000 --output outputs/rebuild-v2/train400.jsonl
python scripts/pipeline.py candidates --split val --retriever hybrid --cache "$CACHE" \
  --k 400 --output outputs/rebuild-v2/val400.jsonl
```

在仓库根目录复算已保存的正式测试分数。`evaluate` 使用已有候选与分数，同时核对逐用户候选。输出目录使用一个新路径。

```bash
python scripts/pipeline.py evaluate \
  --manifest outputs/v2/e4-2025/test/retrieval/v1-hybrid400.jsonl \
  --scores outputs/v2/e4-2025/test/ranking/three-route-din/scores.jsonl \
  --output outputs/v2/reproduce-test-metrics
```

## 关键版本

路径相对于仓库根目录。大型产物保留在工作区，Git 中的配置和报告提供版本索引。可用 `Get-FileHash -Algorithm SHA256 -LiteralPath <路径>` 核对文件。各评分的 sidecar 另记录候选、模型和评分的哈希，CLIP 与双塔索引的 `meta.json` 记录该索引所需的源版本。

| 产物 | 路径 | SHA‑256 |
|---|---|---|
| E1 配置 | `configs/v2/e1.json` | `9957e38a6751ddffb44dbfa9fd82a530e586d0cfe403fe8a7bf7a6ba693b65fb` |
| E2 排序配置 | `configs/v2/e2.json` | `650f6d7510c0d8761ed92105f807945548fbaa6942ad38066ce79a597e7c1e68` |
| E2 双塔配置 | `configs/v2/e2_tower.json` | `652f76972087ec6778dd7b7530c4a0e4acb03092366d53af3fd3da7015b9ee59` |
| CLIP 目录行号 | CLIP 缓存的 `item_ids.npy` | `e27dd44104a7a8d6bc5c9ec3675df0c79ce2a3cd1c5112f19c76d396e0078847` |
| CLIP 训练候选 | `outputs/stage4/budget/train400.jsonl` | `ec446aa64cae0158709200fa72f7dda8d191895e9774d888664be16cb020b094` |
| 三路验证候选 | `outputs/stage4/budget/hybrid400/candidates.jsonl` | `827f850f35ca6499aa36c9d911308e3cd4bf87de03133dd5521c0bf1089bc8f7` |
| LightGBM 降级模型 | `outputs/stage4/budget/ranker400/model.txt` | `f216ca61fe58b7424ed3ed3a63e5568e2f51ef72be3d402f7dd7eec5c51df5bb` |
| E1 五轮双塔 | `outputs/v2/e1-2025/retrieval/tower/two_tower.pt` | `0f9ed2cee4378ecdcaaa6879e82e14c165bf8917d5747a49ffb0ca55eb13bf09` |
| 冻结版排序特征双塔 | `outputs/v2/e2-2025/towers/full/checkpoint/two_tower.pt` | `7c6d840720ab6044c33bd1d83ca883c312445497302094c75737914be1ab22dd` |
| 冻结版向量索引清单 | `outputs/v2/e2-2025/towers/full/index/meta.json` | `b0b3cb644d3384a4dc1155100059fc565bb64b861a06ca62c0ad1fd5073abde1` |
| E2 五折的排序组 | `outputs/v2/e2-2025/training/groups.npz` | `85d669bb26b03a220c8a560ab6aef53828377317c4eced8dde60c88293486ee3` |
| 冻结 DIN | `outputs/v2/e2-2025/models/din-tower/interest_ranker.pt` | `4eaf92db96ea0d772bda47293670bb4c7fb2d31b0e7d9c355bfa7642b7e725b3` |
| E3 四路 DIN | `outputs/v2/e3-2025/models/din-four-route/interest_ranker.pt` | `8844e2ebe5af428f343076765c747ba290211e32804cd5627928744358fb9b50` |
| Qwen 全量封面生成 | `m4-cover-full.tar.gz` | `d4a876a536dc15bf3a0e6bdfcd78a5a7cf9c906f4fb6e75039497b7984374f44` |
| E4 联合语义排序器 | `outputs/v2/e4-2025/model/interest_ranker.pt` | `36f396f4d3d63ce9e0bd30c4d0845b0bae6ad92f1ceda7ad9c09b4a9536fb855` |
| 官方测试冻结配置 | `outputs/v2/e4-2025/test/frozen.json` | `fceb86cc58e2de94b2602eb6dfea08b6fd96a70e61409e95c35f632705eb30d7` |
| 冻结版官方测试指标 | `outputs/v2/e4-2025/test/eval/three-route-din/metrics.json` | `5781ecc80a2ebe38bd0f8d64122276f31e5df284d115b81addca87ab5e6bb3ee` |
