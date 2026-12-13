# V2 M4 封面语义与 E4 排序对照

## Pilot 验收

两个 pilot 使用同一批 300 个 MicroLens 原始视频 ID 和同一个模型版本。新版拆成标题与封面语义、仅封面 OCR 两次独立推理。290 条记录在两版都有效且输入哈希一致。归一化后与原始标题完全相同的 OCR 字段从 69 条降到 0，30 条新结果为空。

抽样对照了原封面。`2757` 的「原神第七天」和 `17866` 的「血条消失术」保留，`7516` 从复制标题改为识别封面字幕 `这是一群诡异的人`。新版仍会偶尔读出孤立的字或数字，部分描述也会把画面或标题扩写成剧情。构造排序特征时，少于两个字母或汉字的 OCR 文本按缺失处理，原始结果随归档保留。

新版有 9 条语义 JSON 带有额外键，1 条 OCR JSON 截断。当前脚本保留约定字段并校验类型，遇到无效响应使用双倍 token 上限重试一次。模型、输入分配和原提示词沿用新版 pilot，因此可以继续使用已有的逐条缓存。`response_policy.json` 记录本次运行的解析和重试规则。300 条中的 290 条新增尝试用时 755.9 秒。按这一段的速度，剩余全量生成约需 14 小时。

## 构造冻结特征

在仓库根目录使用本地 CPU 环境。数据根指向含 `microlens/` 的目录。以下命令假定已拿到 schema-2 全量生成归档和原 CLIP 缓存。

```powershell
python -m pip install -e '.[ranker,semantic]'
$out = 'outputs/v2/e4-2025'
$e2 = 'outputs/v2/e2-2025'
$cache = '<原 CLIP cache>/clip-vit-b32/microlens'
$archive = 'm4-cover-full.tar.gz'
$manifest = 'outputs/stage4/budget/hybrid400/candidates.jsonl'
python scripts/pipeline.py build-cover-features --cache $cache --archive $archive --output "$out/cover-features"
```

主题、描述和实体组成语义文本，可见文字单独成组。每组用字符 2–4 gram 的 TF-IDF 和 64 维截断 SVD 生成冻结向量。这个步骤只读取静态目录内容，特征缓存按原始 item ID 对齐。未生成、无内容或低信息的通道留零向量，打分时以缺失特征处理。

## 固定 Top‑400 验证

第一轮以 E2 三路训练候选和固定的 V1 三路验证 Top‑400 为对照池。两个排序方案使用同一份分折训练组、模型训练配置和双塔特征。新增的四列分别记录语义和 OCR 与最近一条历史的相似度，以及与全部历史的最大相似度。训练时把静态向量封入模型，现有 `rank` 和 `recommend-v2` 路径可以直接使用。

```powershell
python scripts/pipeline.py fit-interest-ranker --cache $cache --training "$e2/training" --towers "$e2/towers" --semantic-cache "$out/cover-features" --threads 3 --output "$out/model"
python scripts/pipeline.py rank --cache $cache --manifest $manifest --ranker-type interest --ranker "$out/model" --towers "$e2/towers" --output "$out/ranking"
python scripts/pipeline.py evaluate --manifest $manifest --scores "$out/ranking/scores.jsonl" --popularity --output "$out/eval"
python scripts/pipeline.py compare --baseline "$e2/eval/din-tower/ranks.jsonl" --variant "$out/eval/ranks.jsonl" --ranking-k 10 --output "$out/eval/paired.json"
```

用全体用户的 NDCG@10、HR@10 和逐用户置信区间做判断，同时报告训练频次 1–10 的目标和原始候选第 101–400 名的前十命中。训练与验证使用的候选及历史合计覆盖 19,189 个视频，本地 300 条 pilot 仅用于工程冒烟。

验证阶段可为 `fit-interest-ranker` 加 `--cover-channels semantic`、`--cover-channels ocr` 或 `--cover-channels none`，分别保留语义、保留 OCR 或将两路标记为缺失。三种模式都保留同样的四列特征。训练和打分产物使用各自的输出目录。
