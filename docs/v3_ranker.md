# V3 精排运行手册（WS6）

结果、消融和失败的尝试见 `reports/v3/ws6-ranker.md`。本页只写怎么跑、怎么读。

## 模型（设计文档第 8 节）

每个候选组织成 8 个宽 64 的 token，经 2 个 RankMixer 块（无参数 token 混合 + 每个 token 独立的 FFN）后平均池化进 MLP：

| token | 内容 |
|---|---|
| 候选 | ID 嵌入（随机或 WS4 用户模型初始化，训练时按 `id_dropout` 随机去掉）+ 投影后的对齐内容向量 |
| 目标注意力 | 候选对完整历史（≤ 50）做 4 头注意力，带按“距今第几条”的相对位置偏置 |
| short | 历史嵌入的均值 + 最新一条 |
| 最匹配兴趣 | 与候选最相似的历史物品嵌入 |
| 路线 | 池内位置与分数、命中路数、最好名次，以及每一路的 log(1+名次)、分数、是否召回（路线集合随候选池：V2 三路或 WS5 六路） |
| 用户模型 | 用户模型对候选的 logit、全库名次分位、最匹配兴趣分数、历史长度 |
| 热度 | log(1+train_freq) 与频次分桶 |
| 内容匹配 | 对齐向量与历史的最大/最近/平均相似度、语义 ID 三层前缀匹配数、话题标签 Jaccard、同类目占比、末条顺序转移、CLIP 标题/封面的最大与最近相似度 |

对照 `model.arch="concat"`：同样的 token 直接拼接后过 MLP。

损失：组内 softmax 交叉熵；难度加权 w = 1 + α·σ(s_neg − s_pos)；与目标对齐向量余弦 > 0.95 的候选不当负例；
`sampling_correction`：组内“随机 49 个”只是池内其余候选的一个样本，按入选概率做 logQ 校正，让训练目标等价于整池 softmax。

## 折规则

第 k 折训练查询的候选池、行为统计、train_freq、对齐向量、语义 ID 和用户模型都只来自第 k 折以外的用户；验证用 full。
不同折的对齐器各自训练，坐标系互不相同（同一视频的折向量与 full 向量余弦约为 0）：相似度特征在各自空间内计算不受影响，
作为模型输入的内容向量先用正交 Procrustes 旋转到 full 空间。语义 ID 簇号各折不对应，只以匹配次数进入特征。
用户模型的原始向量同理只用标量分数。

## 运行

```bash
source scripts/v3/setup_env.sh
python scripts/pipeline.py v3-prepare-queries

# 1. 训练组 + 固定验证池（4 进程约 13 分钟；断点：已完成的折会跳过）
python scripts/pipeline.py v3-prepare-ranker --run groups-v2pool-ws4 --set 'user_model="ws4"'

# 2. 训练（每轮写 last.pt，可续跑；--max-epochs-now 控制单次调用轮数；--device cuda 用于 EC2）
python scripts/pipeline.py v3-fit-ranker --groups groups-v2pool-ws4 --run ws6-main-s2025 --set 'user_model="ws4"'

# 3. 验证集打分、与 V2 DIN 配对比较、延迟、运行记录、发布
python scripts/pipeline.py v3-score-ranker --run ws6-main-s2025 --groups groups-v2pool-ws4 \
  --record ws6-main-s2025 --publish ranker_v2pool_v1
```

- `--set key=JSON` 覆盖配置，点号表示嵌套，例如 `--set model.arch='"concat"'`、`--set hardness_alpha=0`、
  `--set 'model.drop_groups=["route"]'`、`--set training.data='"last_prefix"'`、`--set model.history_cap=5`。
- 同一个 run id 续跑时配置必须一致（`last.pt` 记录配置哈希）。
- `pool="v2_top400"` 是 WS5 `pool_v1` 发布前的替身：训练池按折用 V2 代码重新生成，验证池就是 V2 冻结版验证文件本身，
  所以和 V2 DIN 是同一批候选上的配对比较。

## 产物

`$MMRR_OUTPUT_ROOT/v3/ranker/<run>/`：`best.pt`（服务用检查点，只含 full 内容表）、`last.pt`（续跑）、`train_log.json`、
`scores.jsonl`（契约 `validate_score_row`，候选顺序与输入池一致）、`ranks.jsonl`（可直接给 `v3-compare --variant`）、`metrics.json`。

发布到 `$MMRR_SHARED_ROOT/artifacts/ws6/<name>/`：`model.pt`、`config.json`、`scores.jsonl`、`ranks.jsonl`、`metrics.json`、`train_log.json`、`meta.json`。

## 读取与服务

```python
from mmrr.v3.ranker.scoring import RankerScorer
scorer = RankerScorer(path / "model.pt")          # CPU，特征用 full 物品表、行为统计和用户模型
scores = scorer.score(state, pools)              # 每个池一个 np.ndarray，与 pool.items 逐位对应
```

WS7 服务只改 `configs/v3/serve.json`：`"ranker": {"factory": "mmrr.v3.ranker.scoring:factory", "path": "shared:artifacts/ws6/<name>"}`。
检查点只适用于训练时的池类型：路线特征按路名读取，V2 三路训练的精排不要接到 WS5 六路池上（缺的路一律视为未召回）。
