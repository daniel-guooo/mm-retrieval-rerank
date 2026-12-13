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

# 1. 训练组 + 固定验证池（断点：已完成的折会跳过）
#    WS5 pool_v1：每组 = 目标 + 粗排前 150 + 余下随机 49；验证集保留全部 650 个候选
python scripts/pipeline.py v3-prepare-ranker --run groups-ws5pool-ws4-seq --workers 2 \
  --set 'pool="ws5"' --set 'user_model="ws4"' --set 'coarse="seq"'      # coarse="prerank" 用 WS5 prerank_v1

# 2. 训练（每轮写 last.pt，可续跑；--max-epochs-now 控制单次调用轮数；--device cuda 用于 EC2）
python scripts/pipeline.py v3-fit-ranker --groups groups-ws5pool-ws4-seq --run ws6-ws5pool-s2025 \
  --set 'pool="ws5"' --set 'user_model="ws4"' --set 'coarse="seq"' --set 'model.item_id="user_model"'

# 3. 验证集打分（全 650 + prerank 前 200 + seq 前 200 三个视角，scores.jsonl 用第一个粗排视角）、
#    与 V2 DIN 配对比较、200 候选单线程延迟、运行记录、发布
python scripts/pipeline.py v3-score-ranker --run ws6-ws5pool-s2025 --groups groups-ws5pool-ws4-seq \
  --record ws6-ws5pool-s2025 --publish ranker_v1

# 4. 给 WS5 粗排蒸馏的教师分数（与 pool_v1 的行、候选列逐位对齐）：
#    交叉拟合：先训 5 个去掉第 k 折的 ranker（--set 'training.exclude_folds=[k]'，run 名 <prefix>-fold{k}）
python scripts/pipeline.py v3-ranker-teacher --run ws6-ws5pool-s2025 --groups groups-ws5pool-ws4-seq \
  --fold-runs ws6-ws5pool-xfit
```

V2 Top-400 池（WS5 到位前的开发池，也是 G2 第一条「同一 V2 池上和 V2 DIN 比」的口径）：
`v3-prepare-ranker --run groups-v2pool-ws4 --set 'user_model="ws4"'`，训练、打分同上去掉 `pool` 覆盖。

- `--set key=JSON` 覆盖配置，点号表示嵌套，例如 `--set model.arch='"concat"'`、`--set hardness_alpha=0`、
  `--set 'model.drop_groups=["route"]'`、`--set training.data='"last_prefix"'`、`--set model.history_cap=5`。
- 同一个 run id 续跑时配置必须一致（`last.pt` 记录配置哈希）。
- `pool_k`（采样校正用的池大小）随 `pool` 自动取 400 / 650。
- `pool="v2_top400"` 是 WS5 `pool_v1` 发布前的替身：训练池按折用 V2 代码重新生成，验证池就是 V2 冻结版验证文件本身，
  所以和 V2 DIN 是同一批候选上的配对比较。

## 定稿：ranker_v2_s{seed}（scripts/v3/run_ws6.sh）

每个种子一条流水线：WS5 `pool_v2_s{seed}` + WS4 `user_model_ws3_v2_s{seed}` → 训练组 → 主 ranker → 5 个去掉第 k 折的
交叉拟合 ranker（ID 表从第 k 折用户模型初始化）→ 教师分数（验证集 + 训练折）→ 验证集打分、延迟、运行记录 → 一个 tar。
纯 CPU（4 核 / 15 GB）每个种子约 3 小时；一个容器跑一个种子时输出互不冲突。

```bash
export MMRR_SHARED_ROOT=/mnt/project-files/v3
WS6_DEVICE=cpu WS6_NO_SHUTDOWN=1 WS6_SEEDS=2026 \
  WS6_RESULTS_DIR=/mnt/project-files/v3/aws_results/ws6/s2026 bash scripts/v3/run_ws6.sh
```

设了 `WS6_RESULTS_DIR` 时，tar 按 400 MB 分块拷过去（共享项目目录拒收约 500 MB 以上的单个文件，一个种子的 tar 约 550 MB），附 `.parts.sha256` 并在目标目录校验；还原：`cat ws6_results_s2026.tar.part* > ws6_results_s2026.tar && sha256sum -c ws6_results_s2026.tar.sha256`。

环境变量、输入目录和时长见脚本头部注释。消融：`WS6_ABLATIONS=1 WS6_ABLATION_FRACTION=0.2`（只在第一个种子上做）。

## 产物

`$MMRR_OUTPUT_ROOT/v3/ranker/<run>/`：`best.pt`（服务用检查点，只含 full 内容表）、`last.pt`（续跑）、`train_log.json`、
`scores.jsonl`（契约 `validate_score_row`，候选顺序与输入池一致）、`ranks.jsonl`（可直接给 `v3-compare --variant`）、`metrics.json`。

发布到 `$MMRR_SHARED_ROOT/artifacts/ws6/<name>/`：`model.pt`、`config.json`、`scores.jsonl`、`ranks.jsonl`、`metrics.json`、`train_log.json`、`meta.json`，
有教师分数时还有 `teacher/val/scores.npz`（query_id、candidates (n,650)、scores (n,650)，-inf 为填充）和
`teacher/train/fold{k}_scores.npz`（query_id、scores，与 pool_v1 `train/fold{k}.npz` 对齐）及 `teacher/teacher.json`（是否交叉拟合）。

## 读取与服务

```python
from mmrr.v3.ranker.scoring import RankerScorer
scorer = RankerScorer(path / "model.pt")          # CPU，特征用 full 物品表、行为统计和用户模型
scores = scorer.score(state, pools)              # 每个池一个 np.ndarray，与 pool.items 逐位对应
```

WS7 服务只改 `configs/v3/serve.json`：`"ranker": {"factory": "mmrr.v3.ranker.scoring:factory", "path": "shared:artifacts/ws6/<name>"}`。
检查点只适用于训练时的池类型：路线特征按路名读取，V2 三路训练的精排不要接到 WS5 六路池上（缺的路一律视为未召回）。
