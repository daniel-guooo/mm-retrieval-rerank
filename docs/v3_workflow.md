# V3 开发流程（所有工作流线程必读）

设计以《短视频推荐系统 V3 项目设计文档》为准（第 4 节契约、第 11 节评估、第 13 节工作流）。本页只写执行规则。

## 1. 环境

每个云端容器开工先运行一次（必须 `source`，不要接管道）：

```bash
source scripts/v3/setup_env.sh
```

它会校验并复制共享数据包 `/mnt/project-files/v3/`（说明见该目录的 `README.md`），导出 `MMRR_DATA_ROOT`、`MMRR_OUTPUT_ROOT`、`MMRR_SHARED_ROOT`，并安装 `.[v3,ranker]` 依赖。然后：

```bash
python scripts/pipeline.py v3-prepare-queries   # 协议 A 查询表，约 2 秒
python -m pytest -q tests                        # 全部测试
```

云端容器是 4 核 CPU、15 GB 内存、无 GPU。本项目的模型都很小（19,220 个视频、248,116 个训练目标），用户模型、精排、基线默认在 CPU 上训练。单条命令前台最多 10 分钟：长训练要能断点续跑，按轮次分段执行。

## 2. 分支、PR 与自动合并

- 从 `origin/v3` 切出自己的开发分支，PR 的目标分支是 `v3`，标题以 `[WSn]` 开头。
- 只改自己工作流的目录（`src/mmrr/v3/<模块>/`、`configs/v3/<模块>.json`、`tests/v3/test_<模块>*.py`、`reports/v3/wsN-*.md`）。新命令放在 `src/mmrr/v3/commands/` 下的新文件里，CLI 会自动发现，不要改共享解析器。
- `contracts.py`、`config.py`、`paths.py` 只能追加，不能改名或删字段。
- 自动合并条件（用户已授权）：`python -m pytest -q tests` 全部通过；PR 描述写明做了什么、验收结果和未完成项。满足后用 `gh api -X PUT repos/daniel-guooo/mm-retrieval-rerank/pulls/<n>/merge -f merge_method=squash` 合并进 `v3`。合并前先把最新 `v3` 合进自己的分支再跑一遍测试。
- `reports/v3/leaderboard.csv` 冲突时不要手改，重新运行 `python scripts/pipeline.py v3-leaderboard`。
- `main` 只在 WS9 冻结 V3 后由 `v3` 合并进去。V2 冻结点是 `main` 上的提交 `e4d31f6`（云端无法推送标签）。

## 3. 结果与产物

- 每次正式运行调用 `mmrr.v3.contracts.save_run_record`，写 `reports/v3/runs/<run_id>.json`（随 PR 提交，一次运行一个文件）。`run_id` 形如 `ws4-sasrec-ce-h50-s2025`。
- 本机产物写在 `$MMRR_OUTPUT_ROOT/v3/<stage>/<run_id>/`，容器回收后会丢失。下游线程要用的产物（向量、语义 ID、模型权重、候选池、分数）必须用 `mmrr.v3.contracts.publish(local_dir, "WSn", name)` 发布到 `$MMRR_SHARED_ROOT/artifacts/wsn/<name>/`，并在报告里写明名字。读别人的产物前先 `verify_published`。
- 与 V2 比较用配对 bootstrap：`python scripts/pipeline.py v3-compare --variant <ranks.jsonl>`（默认对照 V2 冻结版验证集，HR@10 11.40%）。结论按 3 个种子中至少 2 个区间下界 > 0。
- 测试集只在 WS9 冻结后跑一次；`metrics.v2_reference_ranks("test")` 默认拒绝读取，`save_run_record` 拒绝未冻结的测试结果。

## 4. 什么时候找用户

只有需要 GPU 的任务（重新编码封面或视频帧、大规模调参）才上 EC2（g6e.xlarge，按需约 $1.86/小时，总预算约 45 GPU 小时，分配见设计文档 13.2）。这时写好 `scripts/v3/run_wsN.sh`：一键运行、断点续跑、结束自动关机，产物打包成一个文件。然后在线程里把命令和预计时长发给用户，等用户回传结果。其余问题自己判断解决，并在报告里记录。

## 5. 完成时

1. PR 合并进 `v3`，报告 `reports/v3/wsN-<主题>.md` 随 PR 提交。
2. 用 `message_thread` 通知总控线程「自动开发 V3 推荐系统」：结果、发布的产物名、对下游的影响。
