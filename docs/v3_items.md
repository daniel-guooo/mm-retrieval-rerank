# V3 物品表示（WS3）运行手册

设计见《V3 项目设计文档》第 4、5 节；结果见 `reports/v3/ws3-items.md`。配置是 `configs/v3/items.json`（字段校验在 `mmrr.v3.items.features.SCHEMA`）。

## 一次跑完（云端 CPU，约 35 分钟）

```bash
source scripts/v3/setup_env.sh
python scripts/pipeline.py v3-prepare-queries
python scripts/pipeline.py v3-build-items                       # 约 2 秒
python scripts/pipeline.py v3-align --fold full                  # 每个版本约 5 分钟（4 轮）
python scripts/pipeline.py v3-align --fold 0,1                   # 单条命令不超过 10 分钟，分段跑；已完成的版本自动跳过
python scripts/pipeline.py v3-align --fold 2,3
python scripts/pipeline.py v3-align --fold 4
python scripts/pipeline.py v3-semantic-ids --source aligned_v1   # full + 5 折
python scripts/pipeline.py v3-semantic-ids --source fusion_clip --name clip_v1
python scripts/pipeline.py v3-items-eval --save-runs             # 写 reports/v3/runs/ws3-knn-*.json
python scripts/pipeline.py v3-items-publish --skip-existing      # 发布到 $MMRR_SHARED_ROOT/artifacts/ws3/
```

对齐器损失的对照实验（SupCon，不属于定稿，每个版本约 10 分钟）：

```bash
python scripts/v3/align_supcon.py fit --loss infonce --seeds 2025 2026 2027            # 重训的基线
python scripts/v3/align_supcon.py fit --loss supcon --seeds 2025 2026 2027
python scripts/v3/align_supcon.py fit --loss supcon_weighted --seeds 2025 2026 2027
python scripts/v3/align_supcon.py eval --losses supcon supcon_weighted --seeds 2025 2026 2027
```

屏蔽已知搭档的对照实验（同样不属于定稿，每个版本约 9 分钟）：

```bash
python scripts/v3/align_mask_partners.py train --partners none --model-seed 2025                 # 重训的基线，另跑 2026、2027
python scripts/v3/align_mask_partners.py train --partners directed --model-seed 2025 --fold all  # full + 5 折；2026、2027 只训 full
python scripts/v3/align_mask_partners.py train --partners both --model-seed 2025                 # 不分先后的搭档定义
python scripts/v3/align_mask_partners.py eval --save-runs                                        # 写报告用的全部数字和运行记录
```

本机产物在 `$MMRR_OUTPUT_ROOT/v3/items/`：

| 路径 | 内容 |
|---|---|
| `item_table.parquet` | item_id、row（模型行号，0 = PAD，1 = UNKNOWN，物品从 2 开始）、title、title_body、hashtags、hashtag_ids、train_freq、train_freq_fold{k}、freq_bucket、has_cover、has_frames、likes、views（后两列是全局快照，只做消融） |
| `hashtags/` | vocab.json（0 = UNK，出现在 ≥ 5 个视频的标签）、bow.npz（N × V 二值 CSR）、item_ids.npy |
| `vectors/{text_clip,cover_clip,fusion_clip}/` | 原始 CLIP 512 维，L2 归一化；fusion_clip 就是 V2 的 CLIP 内容路 |
| `vectors/aligned_v1/` 与 `fold{k}/` | 行为对齐 128 维；fold{k} 只用第 k 折以外的训练用户 |
| `semantic_ids/aligned_v1/` 与 `fold{k}/` | 对齐向量上的 RQ-KMeans 3 × 256（codes.npy int16、codebooks.npy） |
| `semantic_ids/clip_v1/` | fusion_clip 上的 RQ-KMeans（纯内容，不需要折版本） |
| `eval/summary.json`、`eval/ranks/` | v3-items-eval 的全部数字与每条查询的位次 |

## 下游怎么读

```python
from mmrr.v3.items.store import ItemStore

store = ItemStore.published()            # 读 artifacts/ws3/，首次使用时核对 MANIFEST
store.vectors("aligned_v1")              # (19220, 128)，行顺序 = store.item_ids
store.vectors("aligned_v1", fold=k)      # 给第 k 折训练用户生成特征时用
store.vectors("aligned_v1", padded=True) # (19222, 128)，按模型行号排列，前两行为 0
store.semantic_ids("aligned_v1", fold=k) # (19220, 3)
store.row(item_id)                       # 模型行号；未知 ID 返回 1（UNKNOWN）
store.rows(ids, min_freq=3, fold=k)      # 设计 5.4：训练频次 < 3 的视频共享 UNKNOWN 行
store.train_freq(fold=k); store.hashtags(item_id); store.hashtag_bow()
```

规则：验证、测试用 full 版本；给训练用户（交叉拟合）生成特征时，第 k 折用户只能用 `fold=k` 的向量、语义 ID 和 `train_freq(fold=k)`。每次加载都会核对 item_ids 和 fold，不一致直接报错。

## 防泄漏

- 只读 `train.tsv`；验证、测试用户不进入任何拟合（`test_validation_and_test_users_never_enter_fitting`）。
- fold{k} 的共现对、频次、logQ 都只来自第 k 折以外的用户；改写第 k 折用户的全部序列后，fold{k} 向量逐字节不变（`test_fold_vectors_do_not_depend_on_fold_users_behaviour`）。
- 折分配与 WS0 的查询表相同（`mmrr.v3.data.queries.fold_assignment`，种子 2025）。
