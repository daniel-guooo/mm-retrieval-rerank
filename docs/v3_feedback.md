# V3 反馈扩展运行手册（WS8）

结果、消融和结论见 `reports/v3/ws8-feedback.md`。本页只写怎么跑、怎么读。全部在 CPU 上运行，不需要 EC2。4 核机器上：协议 B 一个基础模型约 1 小时，一个种子的三种方式验证 + 测试约 1.5 小时，一次全量重训约 1 小时；协议 C 一个模型约 20–30 分钟，融合网格约 3 分钟。`--threads` 控制每个进程的线程数。

## 协议 B：流式更新模拟（v3-temporal-sim）

```bash
source scripts/v3/setup_env.sh
# 基础模型（训练期 = 前 80% 交互，验证集早停）+ 三种方式在验证日期上逐日评估
python scripts/pipeline.py v3-temporal-sim --run-id ws8-tsim-notb-s2025 --seed 2025
# 消融：用户模型加相对时间偏置（HSTU / TiSASRec 式，默认关闭）
python scripts/pipeline.py v3-temporal-sim --run-id ws8-tsim-tb-s2025 --seed 2025 --set temporal.time_bias=true
# 定稿后只跑一次：验证 + 测试日期。retrain 很慢，可以先跑其余三种，之后再补 retrain，已有的名次文件会被复用；
# 最后一次调用加 --record 写运行记录（frozen=true，同一个 run id 只能写一次）
python scripts/pipeline.py v3-temporal-sim --run-id ws8-tsim-final-s2025 --seed 2025 \
  --modes static,update_graph_pop,incremental --final
python scripts/pipeline.py v3-temporal-sim --run-id ws8-tsim-final-s2025 --seed 2025 --modes retrain --final --record
```

- 评估单位 = 验证 / 测试期的每一天（北京时间；切点所在的两天各拆成两段）。每个单位先评估、再学习：
  `static` 什么都不更新；`update_graph_pop` 只更新行为图、热度和 ID 词表；`incremental` 另外用当天查询把用户模型微调 1 轮；
  `retrain` 在抽样日期用该日之前的全部数据从头训练（轮数 = 基础模型的最佳轮数）。用户历史始终是实时的。
- 每条查询记录目标在全库（19,220）里的名次：用户模型、行为图（有 / 无时间衰减）、热度各自单独，以及
  `z(用户模型) + wg·z(行为图) + wp·z(热度)` 的整个权重网格；融合权重只在验证日期上按方式各选一次。
- `--set temporal.KEY=VALUE` 覆盖配置。基础模型按「模型相关键」的哈希和种子缓存在
  `$MMRR_OUTPUT_ROOT/v3/feedback/_cache/base/`，只改微调、图、热度、融合的键会复用它。`--max-minutes` 给基础模型训练限时，
  返回 75 表示暂停，再运行同一条命令即可续跑。
- 输出 `$MMRR_OUTPUT_ROOT/v3/feedback/<run_id>/`：`ranks_<mode>_{val,final}.parquet`（每条查询一行，含 `target_new_day`
  当天首次出现的视频、`target_new` 训练期没见过的视频）、`summary_{val,final}.json`（逐日指标、合并指标、相对 static 的配对 bootstrap）。
- 物品内容只用 CLIP（标题 + 封面，事先已知的目录信息）。WS3 的对齐向量和语义 ID 是用协议 A 训练用户的全时段行为拟合的，
  在时间切分下含未来信息，所以这里不用。

## 协议 C：KuaiRand 多目标（v3-kuairand-fit / v3-kuairand-fuse）

```bash
# 多任务模型：默认 PLE，训练集只用 4/09–4/21 的常规日志（严格早于随机曝光日期）
python scripts/pipeline.py v3-kuairand-fit --run-id ws8-kr-ple-s2025 --seed 2025
python scripts/pipeline.py v3-kuairand-fit --run-id ws8-kr-mmoe-s2025 --seed 2025 --set 'kuairand.arch="mmoe"'
python scripts/pipeline.py v3-kuairand-fit --run-id ws8-kr-sb-s2025 --seed 2025 --set 'kuairand.arch="shared_bottom"'
# 同期对照：训练集加上 4/22–5/08 的常规日志
python scripts/pipeline.py v3-kuairand-fit --run-id ws8-kr-ple-all-s2025 --seed 2025 --set 'kuairand.train_period="all"'
# 融合：在验证日期的用户列表上网格搜索权重，画 Pareto 曲线
python scripts/pipeline.py v3-kuairand-fuse --run-id ws8-kr-fuse-ple-s2025 --fit-runs ws8-kr-ple-s2025
# 定稿后只跑一次：每个种子预测测试日期（已有 model.pt 时只做预测），再用验证集选出的权重在测试集上比较
python scripts/pipeline.py v3-kuairand-fit --run-id ws8-kr-ple-s2025 --seed 2025 --final --record
python scripts/pipeline.py v3-kuairand-fuse --run-id ws8-kr-fuse-final-s2025 --fit-runs ws8-kr-ple-s2025 --final --record
```

- 任务：click、long_view、like、hate（BCE）和观看时长 watch（D2Q：按视频时长分 10 桶，预测桶内播放时长分位，
  桶边界和分位只用所选训练行拟合；预测分位再按训练分位映射回毫秒，用于跨桶的 XAUC）。
- 骨干：特征嵌入 + 目标注意力（最近 30 个点击）+ 平均池化 → `shared_bottom` / `mmoe` / `ple`（一层 CGC）→ 各任务塔。
- 指标全部在随机曝光日志上算：各任务 AUC / GAUC、时长 XAUC、以长看为相关性的 NDCG@10（按用户列表）。
- 融合：`final = Σ w_k · f(p_k)`，`f` 默认是用户列表内的百分位名次。目标 = 前 K（默认 10）个里的长看率 + 点赞率 − 讨厌率，
  只用至少 2K 条曝光的用户列表；另报一组「均衡」权重（三个比率各自除以验证集基础比率再相加）。输出 `grid_<fit_run>.csv`、`fusion_{val,final}.json` 和 `pareto_*.svg`。
- `--publish NAME`（v3-kuairand-fit）把模型和预测发布到 `artifacts/ws8/NAME/`。

## 读取

```python
import pandas as pd
ranks = pd.read_parquet(".../feedback/ws8-tsim-final-s2025/ranks_incremental_final.parquet")
preds = pd.read_parquet(".../feedback/ws8-kr-ple-s2025/preds_test.parquet")   # p_click, p_long_view, ... + 标签
```
