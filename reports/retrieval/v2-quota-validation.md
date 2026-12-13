# V2.1 双塔候选配额验证

## 实验协议

在 MicroLens 同一批 5,000 名官方验证用户上评估。总候选预算 K=400。三路基线用 CLIP、共现和顺序转移，原四路基线用同一 RRF 常数 60、路线权重 1/1/2/1 合并。配额方案先构建三路 Top‑400，按双塔原始顺序选最多 `q` 个三路 Top‑400 以外的视频，再从三路候选头部补足到 400。实际可选的新视频数不足 `q` 时，剩余名额回到三路。合并后用同一套四路 RRF 计算特征与初始名次，候选 ID 去重并排除观看历史。

1. **固定排序器。** 使用冻结的 E2 DIN 比较三路、原四路 RRF 和配额 25、50、100。预先规定在三个正配额中按验证集 NDCG@10 选一项，同分取较小配额。
2. **候选池匹配训练。** 使用固定配额和五折留出用户重新生成自然训练候选。每一折用排除该折用户的双塔、行为图和热度，保留全量训练用户构建的验证路线。同目标函数、历史长度、候选预算和网络配置对比三路 DIN、四路 RRF 匹配 DIN 和配额匹配 DIN。
3. **第二个种子。** 在 seed 2026 重训全量与五个分折双塔，重新分折构建三套排序训练样本并训练三套 DIN。沿用 seed 2025 选定的配额。指标以同一批验证用户为分母，配对 bootstrap 在每个种子内分别进行。

「新增目标」指三路候选池未命中、另一候选池命中的真实下一条视频。「原前十保留率」的分母为同种子三路 DIN 的全部前十命中。候选完全相同时也报告原位于召回 101–400 名的目标进入前十的变化。正式 test 产物沿用 [V2 冻结记录](v2-e4-validation.md)，本轮所有候选调整、训练和评估都在 train/val 上完成。

## 固定 E2 DIN 的配额筛选

| 候选池 | Recall@400 | HR@10 | NDCG@10 | 新增目标 / 进入前十 | 丢失目标 | 原前十保留率 |
|---|---:|---:|---:|---:|---:|---:|
| 三路基线 | 29.30% | 11.40% | 0.06608 | — | — | 100.00% |
| 原四路 RRF | 36.24% | 11.18% | 0.06516 | 384 / 1 | 37 | 93.33% |
| 双塔配额 25 | 32.24% | 11.10% | 0.06470 | 172 / 0 | 25 | 93.16% |
| 双塔配额 50 | 34.28% | 11.14% | 0.06482 | 302 / 0 | 53 | 93.16% |
| 双塔配额 100 | 36.38% | 11.26% | 0.06523 | 474 / 1 | 120 | 93.16% |

按预设规则锁定配额 100。三个配额的 15,000 条清单均通过完整预算、排除历史、候选去重、三路高位保留及新候选来源校验。配额 100 在每个请求中保留三路前 300 个候选，三路第 301–400 名中有 120 个真实目标被移出；原 RRF 融合丢失了 37 个三路真目标。固定 DIN 只把 474 个新目标中的 1 个送进前十，匹配重训用于衡量这个排序瓶颈。

## 2025 候选池匹配重训

| 方案 | Recall@400 | HR@10 | NDCG@10 | 新增目标 / 进入前十 | 原前十保留率 |
|---|---:|---:|---:|---:|---:|
| 三路 + 匹配 DIN | 29.30% | 11.40% | 0.06608 | — | 100.00% |
| 原四路 RRF + 匹配 DIN | 36.24% | 11.36% | 0.06553 | 384 / 14 | 91.58% |
| 配额 100 + 匹配 DIN | 36.38% | 11.46% | 0.06647 | 474 / 21 | 90.70% |

用 6,358 个分折自然命中训练组重训后，配额池里同一批 474 个新增目标的前十命中从 1 个上升到 21 个。相对三路，新增目标贡献了 21 个前十命中，丢失的目标带走 5 个，两套都召回的目标净少 13 个，合计净增 3 个。相对三路的 NDCG@10 差值为 **+0.00039**，95% CI 为 [−0.00149, +0.00228]；相对原四路 RRF 为 **+0.00093**，95% CI 为 [−0.00096, +0.00276]。

## 2026 独立训练种子复核

三路、原四路 RRF、配额 100 分别用 5,208、6,302、6,306 个自然命中的五折组训练。每个方案的分折查询数均为 18,000，候选预算和优化配置与 2025 一致。

| 方案 | Recall@400 | HR@10 | NDCG@10 | 新增目标 / 进入前十 | 原前十保留率 |
|---|---:|---:|---:|---:|---:|
| 三路 + 匹配 DIN | 29.30% | 11.70% | 0.06837 | — | 100.00% |
| 原四路 RRF + 匹配 DIN | 36.08% | 11.98% | 0.06882 | 380 / 12 | 91.45% |
| 配额 100 + 匹配 DIN | 36.60% | 11.86% | 0.06711 | 485 / 22 | 89.74% |

配额 100 相对三路的 NDCG@10 差值为 **−0.00125**，95% CI 为 [−0.00318, +0.00074]；相对原四路 RRF 为 **−0.00171**，95% CI 为 [−0.00381, +0.00040]。配额相对三路新增的前十命中有 22 个，丢失的目标带走 10 个，两套都召回的目标净少 4 个，合计净增 8 个。两种子均用同一验证用户集合，区间按每个种子内的用户配对计算。

直接以四路 RRF 为参照，两个种子的配额池分别找回 127 和 141 个 RRF 漏召回的目标，它们在配额 DIN 上均位于前十之外。两种子都丢掉了 7 个 RRF 原有的前十命中。配额在两轮中增加 Recall 和相对三路的新增目标前十数，NDCG@10 的差值随种子改变方向，且相对三路的原前十保留率在两轮均低于原四路 RRF。冻结三路 + E2 DIN 仍作为当前主线，配额作为可复现实验保留。

## 单请求延迟与验收

同一台机器、同一批 200 名验证用户、同样的 15 条预热和单线程串行测量。计时包含召回、排序与列表输出，模型和索引已加载。

| 种子 | 方案 | 召回 P50 / P95（ms） | 排序 P50 / P95（ms） | 端到端 P50 / P95（ms） |
|---:|---|---:|---:|---:|
| 2025 | 三路 + DIN | 18.92 / 24.98 | 9.51 / 12.36 | 28.69 / 36.76 |
| 2025 | 原四路 RRF + DIN | 20.39 / 29.27 | 7.83 / 11.18 | 27.95 / 39.27 |
| 2025 | 配额 100 + DIN | 25.42 / 35.02 | 8.33 / 11.76 | 34.15 / 45.95 |
| 2026 | 三路 + DIN | 16.50 / 25.97 | 8.15 / 12.39 | 25.48 / 37.29 |
| 2026 | 原四路 RRF + DIN | 23.12 / 33.19 | 8.30 / 11.66 | 31.46 / 43.41 |
| 2026 | 配额 100 + DIN | 24.54 / 32.53 | 8.47 / 11.13 | 32.68 / 42.87 |

六份排序清单各自的候选和评分哈希均通过校验，标签和验证用户集合一致。逐折核验了十份双塔的训练目录覆盖、前缀统计和留出用户。单请求测试在五条验证历史上与固定 DIN 的离线前十一致，匹配模型的演示返回 400 个候选中的十个唯一 ID。77 项测试通过。V2 的 29 个冻结测试文件哈希全部与本轮开始时一致，README 的已有分数复算命令也通过验证。

| 本轮产物（相对 `outputs/v2/quota/`） | SHA‑256 |
|---|---|
| `selection.json` | `07b0ef010677d90f55cb13359a57d8cf9acfa3e3ce32ac48d5dd1a102f937dd4` |
| `2025/matched/model/interest_ranker.pt` | `b2a95f4320f1d27260e7aa69639435900a4ef40d0385e4135ccef6701dc5a902` |
| `2026/models/quota/interest_ranker.pt` | `277fead1187721d30b7b60b7cc2a273ecb36a8302316d64fff0a6d6d2dd46947` |

## 复现入口

先准备 [V2 的数据和缓存](../../docs/v2_experiment_index.md)。以下示例使用 seed 2025 和锁定的 100 个配额。固定 DIN 阶段将 `rank` 的模型设为 E2 DIN。匹配阶段使用下列新模型。无配额 RRF 采用 `--tower-quota 0`。第二个种子将塔和排序配置的 `seed` 均设为 2026，并依 [E2 运行手册](../../docs/v2_ranking.md) 先训练六份对应双塔。

```powershell
$cache = '<CLIP 缓存>/clip-vit-b32/microlens'
$towers = 'outputs/v2/e2-2025/towers'
$dest = 'outputs/v2/quota/reproduce-q100'
$q = 100
python scripts/pipeline.py candidates --split val --retriever hybrid-two-tower --v2-config configs/v2/e2_tower.json --cache $cache --two-tower "$towers/full/checkpoint" --video-embeddings "$towers/full/index" --k 400 --tower-quota $q --output "$dest/candidates.jsonl"
python scripts/pipeline.py prepare-interest-training --cache $cache --clip-manifest outputs/stage4/budget/train400.jsonl --retrieval-towers $towers --tower-quota $q --output "$dest/training"
python scripts/pipeline.py fit-interest-ranker --cache $cache --training "$dest/training" --towers $towers --threads 3 --output "$dest/model"
python scripts/pipeline.py rank --cache $cache --manifest "$dest/candidates.jsonl" --ranker-type interest --ranker "$dest/model" --towers $towers --output "$dest/ranking"
python scripts/pipeline.py evaluate --manifest "$dest/candidates.jsonl" --scores "$dest/ranking/scores.jsonl" --popularity --output "$dest/eval"
python scripts/pipeline.py compare --different-candidates --ranking-k 10 --baseline outputs/v2/e2-2025/eval/din-tower/ranks.jsonl --variant "$dest/eval/ranks.jsonl" --output "$dest/eval/paired-three.json"
```

`recommend-v2` 与 `benchmark-v2` 同样接收 `--tower-quota`。实际配置和 5,000 名用户的逐条结果位于 `outputs/v2/quota/`，其中 `selection.json` 记录筛选规则、配额及各候选清单哈希。
