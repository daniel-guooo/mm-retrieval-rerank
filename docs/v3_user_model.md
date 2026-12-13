# V3 用户模型运行手册（WS4）

结果、消融和失败的尝试见 `reports/v3/ws4-user-model.md`。本页只写怎么跑、怎么读。

## 模型

- 物品编码 e_i = ID 嵌入 + Σ 语义 ID 嵌入 + P·内容向量（`item_encoding` 里三项可任选）。训练出现次数低于
  `id_min_freq`（τ，默认 3）的视频共享 UNKNOWN 行；有 ID 的视频训练时按 `id_dropout` 随机去掉 ID 分支。
- Pre-LN 因果 Transformer（默认 128 维、2 层、4 头），可学习位置向量，历史上限 50（从旧到新）。
- 训练：每个位置对 19,220 个视频做全量 softmax 交叉熵，分母里去掉该用户看过的其他视频；早停看验证集 NDCG@10。
  `history_len < 50` 时自动改为每条查询一条序列（`train_mode=prefix`），保证每个目标只看到上限内的历史。
- 多兴趣头：K 个可学习查询对隐状态做因果注意力池化；默认在主干早停后冻结主干单独训练（`interest_detach=true`），
  不影响 short 向量。
- 打分：`score=dot`（点积）或 `score=cosine`（L2 归一化 + 温度）。输入侧与输出侧共用同一张物品表。

## 运行

```bash
source scripts/v3/setup_env.sh
python scripts/pipeline.py v3-prepare-queries

# 训练：full + 5 折，种子 2025。每次调用最多 --max-minutes 分钟，返回 75 表示“没跑完，再调用一次”
until python scripts/pipeline.py v3-fit-user-model --run-id ws4-um-ws3-v2-s2025 --seed 2025 --fold all; \
  do [ $? -eq 75 ] || break; done

# 校验 6 套权重、写运行记录、发布给 WS5/WS6
python scripts/pipeline.py v3-export-user-model --run-id ws4-um-ws3-v2-s2025 --record \
  --publish user_model_ws3_v2_s2025

# 与 V2 冻结版配对比较（验证集）
python scripts/pipeline.py v3-compare --variant $MMRR_OUTPUT_ROOT/v3/user_model/ws4-um-ws3-v2-s2025/full/ranks_val.jsonl
```

- `--set key=value` 覆盖配置（值按 JSON 解析），例如消融 `--set 'item_encoding=["id"]'`、`--set history_len=5`、
  `--set 'loss="bce_sampled"'`。第一次调用会把解析后的配置钉在 `run_config.json`，同一个 run id 换配置会报错。
- `--set window_bucket=false`：窗口训练时不按长度分组成批（默认分组以减少填充），用于检验批内用户构成的影响。
- `--fold full | 0..4 | folds | all`。fold k 只用第 k 折以外的训练用户（物品频次、ID 词表也只按这些用户统计）。
  折模型默认训练到 full 模型的最佳轮数为止（`--fold-epochs` 可改），不再等早停耐心。
- 断点：每轮结束写 `checkpoint.pt`；批次顺序、dropout、负样本都按 (seed, epoch) 重新播种，续跑与一次跑完逐字节一致。
- 默认配置（`configs/v3/user_model.json`，第二版）的内容向量与语义 ID 来自 WS3 的 `vectors_aligned`、`semantic_ids`，
  fold k 模型读 WS3 的 fold k 子目录；缺 fold 子目录会直接报错。第一版（ID + CLIP）用
  `--set 'item_encoding=["id","content"]' --set 'content_vectors="clip"' --set 'semantic_ids=""' --set lr_decay_epochs=16 --set max_epochs=16` 复现。
- CPU bf16 4 线程约 35 秒一轮、2 线程约 60 秒一轮（全量 softmax，24.8 万个目标）；`--threads`、`--device cuda` 可改。
  一个种子的 full + 5 折在 4 核上约 1.5–2 小时。

## 产物

`$MMRR_OUTPUT_ROOT/v3/user_model/<run_id>/`（发布后在 `$MMRR_SHARED_ROOT/artifacts/ws4/<name>/`）：

| 文件 | 内容 |
|---|---|
| `run_config.json`、`export.json` | 解析后的配置与哈希、种子；各折最佳轮数与文件哈希、验证集指标 |
| `{full,fold0..fold4}/model.pt` | Transformer 权重 + 物化的输入侧物品表（推理不需要 CLIP 或 WS3 向量）+ `encoder_state`（ID/语义 ID/投影原始权重，供精排初始化） |
| `{...}/item_ids.npy`、`item_embeddings.npy` | 行顺序（= CLIP 缓存顺序，行 0/1 为 PAD/UNKNOWN 不在其中）与输出侧物品向量 (N, d) float32 |
| `{...}/config.json`、`meta.json` | 结构、配置、种子、折号（full 为 null）、训练日志、输入与文件 sha256 |
| `full/ranks_val.jsonl`、`full/metrics_val.json` | 验证集每用户命中位次（全库排序）与指标（含分组、历史 5 输入、多兴趣路召回、单请求延迟） |

## 读取

```python
from mmrr.v3 import paths
from mmrr.v3.contracts import verify_published
from mmrr.v3.user_model.api import UserModel

root = paths.artifact_dir("WS4", "user_model_ws3_v2_s2025")
verify_published(root)
model = UserModel.load(root, fold=None)        # 验证/测试/服务用 full；给训练用户生成候选用 fold=k
state = model.encode(histories)                # 原始视频 ID，从旧到新；空历史退化为 [UNKNOWN]
scores = model.score_all(state)                # (B, 19220)，按 model.item_ids 排列，看过的视频为 -inf
seq = model.topk(state, 300)                   # seq 路：[(item_id, score)]，同分按 item ID 升序
multi = model.score_interests(state)           # (B, K, 19220)，multi 路每个兴趣各取前 40
emb = model.item_embeddings()                  # (19220, d) 输出侧物品向量
```

`load` 会核对 `meta.json` 里的文件哈希和折号，不一致直接报错。训练用户的候选必须用排除该用户所在折的 fold 模型
（折分配见 `queries/train.parquet` 的 `fold` 列），验证、测试用 full。
