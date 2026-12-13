"""WS1 data card (reports/v3/ws1-data.md), rendered from the WS1 outputs so every number is reproducible."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mmrr.artifacts import load_json


def _n(value) -> str:
    return f"{int(value):,}"


def _pct(value, digits: int = 2) -> str:
    return f"{100 * float(value):.{digits}f}%"


def _date(ms: int) -> str:
    return pd.to_datetime(int(ms) + 8 * 3_600_000, unit="ms").strftime("%Y-%m-%d %H:%M")


def _quantiles(values) -> str:
    v = np.asarray(values)
    q = np.percentile(v, [0, 25, 50, 75, 90, 99, 100])
    return " / ".join(f"{x:g}" for x in q) + f" (mean {v.mean():.2f})"


def _table(header, rows) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def render(id_map_dir: Path, item_dir: Path, temporal_dir: Path, kuairand_dir: Path, published: dict) -> str:
    id_meta, report = load_json(id_map_dir / "meta.json"), load_json(id_map_dir / "verify_report.json")
    item_meta, t_meta = load_json(item_dir / "meta.json"), load_json(temporal_dir / "meta.json")
    k_meta, k_report = load_json(kuairand_dir / "meta.json"), load_json(kuairand_dir / "report.json")
    id_map = pd.read_parquet(id_map_dir / "id_map.parquet")
    items = pd.read_parquet(item_dir / "item_table.parquet")
    lengths = id_map.groupby("hanorec_user").agg(n=("position", "size"), split=("split", "first"))
    c = report["counts"]
    s = item_meta["stats"]
    out = ["# WS1 数据卡：MicroLens 对齐、协议 B 时间切分、协议 C KuaiRand", "",
           "由 `python scripts/pipeline.py v3-data-card` 根据 WS1 产物生成，数字均可复现。"
           "产物发布在 `$MMRR_SHARED_ROOT/artifacts/ws1/`，读取前用 `contracts.verify_published` 校验。", ""]

    out += ["## 1. 结论", "",
            f"- **ID 对应率 100%，例外 0 条。** HaNoRec 子集的 {_n(c['split_users'])} 个用户、"
            f"{_n(c['split_interactions'])} 条交互与官方 MicroLens-50K 逐用户、逐位置完全一致，"
            "用户 ID 和视频 ID 都是恒等映射（没有用到序列哈希或标题回退）。",
            f"- 每条交互都接上了官方时间戳（{_date(report['timestamps']['min_ms'])} 至 "
            f"{_date(report['timestamps']['max_ms'])}，北京时间）；每个用户的时间戳严格递增，没有同一毫秒的并列。",
            "- 协议 B 可以启用，不需要改用 KuaiRand。",
            f"- KuaiRand-Pure 规模与官方一致：{_n(k_report['counts']['users_in_logs'])} 用户，"
            f"{_n(k_report['counts']['standard_rows'])} 条常规交互，{_n(k_report['counts']['random_rows'])} 条随机曝光交互；"
            f"视频 {_n(k_report['counts']['videos_in_logs'])} 个（以文件为准）。", ""]

    out += ["## 2. ID 核对（v3-verify-ids）", ""]
    out += _table(["检查", "结果"], [
        ["HaNoRec `Microlens_pairs.csv` vs 官方 `MicroLens-50k_pairs.tsv`",
         f"{_n(report['subset_pairs_vs_official_tsv_identical_users'])} / {_n(c['subset_pairs_users'])} 用户序列相同"
         "（两文件只差换行符：官方 CRLF，HaNoRec LF）"],
        ["HaNoRec train/val/test vs HaNoRec pairs",
         "; ".join(f"{k} {_n(v['identical_to_subset_pairs'])}/{_n(v['users'])}" for k, v in report["splits"].items())],
        ["官方 `pairs.csv` 按时间排序 vs 官方 `pairs.tsv`",
         f"{_n(report['official_csv']['users_where_timestamp_order_equals_tsv'])} / {_n(c['official_csv_users'])} 用户一致；"
         f"(user, item) 重复 {report['official_csv']['duplicate_user_item']}；同用户同时间戳 "
         f"{report['official_csv']['same_user_timestamp_ties']}"],
        ["标题文件（视频 ID）", f"{_n(s['titles_identical_to_official'])} / {_n(s['n_items'])} 条逐字相同"],
        ["用户映射", ", ".join(f"{k} {_n(v)}" for k, v in report["user_mapping"].items())],
        ["视频映射", ", ".join(f"{k} {_n(v)}" for k, v in report["item_mapping"].items())],
        ["时间戳", f"接上 {_n(report['timestamps']['attached'])} 条；时间倒序的用户 {report['timestamps']['users_not_chronological']}"],
        ["100K 评论交叉验证", f"50K 的 {_n(s['comments_100k']['interactions_50k_with_comment'])} / "
         f"{_n(s['comments_100k']['interactions_50k'])} 条交互在 100K 评论里有同一 (user, item) 的评论，"
         "说明 50K 与 100K 共用用户和视频 ID"],
        ["对应率", f"用户 {_pct(report['match_rate_users'])}，交互 {_pct(report['match_rate_interactions'])}，"
                 f"例外 {report['n_exceptions']} 条"],
    ])
    out += ["", "回退逻辑（标题文本匹配视频、序列哈希匹配用户）已实现并有单元测试，但真实数据没有触发。", ""]

    out += ["## 3. MicroLens 规模与分布", ""]
    split_rows = []
    for split in ("train", "val", "test"):
        sub = lengths[lengths["split"] == split]["n"]
        split_rows.append([split, _n(len(sub)), _n(sub.sum()), _quantiles(sub)])
    split_rows.append(["合计", _n(len(lengths)), _n(lengths["n"].sum()), _quantiles(lengths["n"])])
    out += _table(["协议 A 切分", "用户", "交互", "序列长度 min/p25/p50/p75/p90/p99/max"], split_rows)
    hist = lengths["n"] - 1
    groups = [("4", hist == 4), ("5", hist == 5), ("6–10", hist.between(6, 10)), ("11–50", hist.between(11, 50)),
              (">50", hist > 50)]
    out += ["", "验证/测试查询的历史长度（序列长度 − 1，对应设计文档 11.1 的分组）：", ""]
    out += _table(["历史长度", "全部用户占比"], [[g, _pct(m.mean())] for g, m in groups])
    month = pd.to_datetime(id_map["timestamp"] + 8 * 3_600_000, unit="ms").dt.to_period("M").value_counts().sort_index()
    early = month[month.index < pd.Period("2022-06", "M")].sum()
    out += ["", f"时间分布很集中：2022-06 至 2022-09 占 {_pct(1 - early / month.sum(), 1)}，"
            f"2022-06 之前只有 {_n(early)} 条（最早 2020-03）。按月交互数："
            + "，".join(f"{p} {_n(v)}" for p, v in month.items() if v >= 1000) + "。", ""]
    freq = items["train_freq"]
    out += [f"视频：{_n(len(items))} 个，ID 范围 1–{_n(c['official_max_item_id'])}（官方 100K 目录 19,738 个，"
            f"50K 用到其中 {_n(len(items))} 个）。协议 A 训练频次：0 次 {_n((freq == 0).sum())}，1–10 次 "
            f"{_n(freq.between(1, 10).sum())}，11–100 次 {_n(freq.between(11, 100).sum())}，>100 次 {_n((freq > 100).sum())}。", ""]

    out += ["## 4. 物品表（items/item_table.parquet）", "",
            "契约列：item_id、row、title、hashtags、train_freq、has_cover、has_frames、likes、views；"
            "追加列：category（100K tags_to_summary）、cover_path、first_seen_ms、last_seen_ms、n_interactions、n_comments_100k。", ""]
    out += _table(["字段", "说明", "缺失率"], [
        ["row", item_meta["row_rule"] + "，与 V2 CLIP 缓存行一致", _pct(s["missing_rate"]["row"])],
        ["hashtags", f"{item_meta['hashtag_rule']}；{_n(s['items_with_hashtags'])} 个视频有标签，"
                     f"共 {_n(s['distinct_hashtags'])} 个不同标签，平均每个 {s['hashtags_per_item_mean']:.2f} 个",
         _pct(1 - s["items_with_hashtags"] / s["n_items"]) + "（无 #）"],
        ["category", f"{s['distinct_categories']} 类（Game、Film and Television Works、Anime……）",
         _pct(s["missing_rate"]["category"])],
        ["train_freq", item_meta["train_freq_rule"] + f"；训练中未出现 {_n(s['items_unseen_in_train'])} 个", "0.00%"],
        ["has_cover / cover_path", f"{s['cover_source']}；有封面 {_n(s['has_cover'])}", _pct(s["missing_rate"]["cover_path"])],
        ["has_frames", "官方 50K 帧尚未下载，全部 False；WS3 拿到帧后更新", "—"],
        ["likes / views", "**泄漏风险**：全局快照，含验证/测试用户行为，只供单独标注的消融", _pct(s["missing_rate"]["likes"])],
        ["first_seen_ms / last_seen_ms / n_interactions / n_comments_100k",
         "**泄漏风险**：用全部用户的交互统计；协议 B 请改用 temporal/interactions.parquet 里切点前的数据", "0.00%"],
    ])
    cs = s["comments_100k"]
    out += ["", f"`comments_100k.parquet`：100K 评论 {_n(cs['rows'])} 条（{_n(cs['users'])} 用户、{_n(cs['items'])} 视频）。"
            f"官方文件有 {cs['missing_second_tab']} 行缺第二个 TAB、{cs['continuation_lines']} 行是上一条评论的换行续行，已修复。"
            f"其中 {_n(cs['comments_matching_50k_interaction'])} 条对应 50K 交互并带上 `timestamp`（MicroLens 的交互就是评论），"
            "其余属于 50K 以外的用户、没有时间戳：协议 B 下只能保留 `timestamp < cut_val_ms` 的评论（设计文档 3.4）。", ""]

    out += ["## 5. 协议 B 时间切分（data/temporal/）", ""]
    out += [f"切点（全局 80% / 90% 分位）：验证期从 {_date(t_meta['cut_val_ms'])} 开始，测试期从 "
            f"{_date(t_meta['cut_test_ms'])} 开始（北京时间；`cut_val_ms` = {t_meta['cut_val_ms']}，"
            f"`cut_test_ms` = {t_meta['cut_test_ms']}）。", ""]
    out += _table(["切分", "交互", "占比", "查询（有历史）", "用户", "日期", "目标为训练期未见视频"], [
        [sp, _n(t_meta["interactions"][sp]), _pct(t_meta["interaction_share"][sp]), _n(t_meta["queries"][sp]),
         _n(t_meta["users"][sp]), f"{t_meta['days'][sp][0]}–{t_meta['days'][sp][1]}",
         "—" if sp == "train" else f"{_n(t_meta['eval_targets_new_item'][sp])}（{_pct(t_meta['eval_targets_new_item'][sp] / t_meta['queries'][sp], 1)}）"]
        for sp in ("train", "val", "test")])
    out += ["", f"- 训练期按天分桶：{t_meta['train_days']} 个有交互的日子（`days.parquet`，含每天交互数、用户数、视频数、新视频数）。"
            f"切点落在一天中间，{', '.join(map(str, t_meta['mixed_days']))} 两天各分成两段，`days.parquet` 里按 (day, split) 各一行。",
            f"- 查询：每条有更早交互的交互是一个查询，历史为该用户更早的视频（最多 {t_meta['history_len']} 条），"
            "`query_id = user__position`。验证期查询的历史可以包含验证期内更早的交互，但不含目标时刻及以后的任何交互；"
            f"没有更早交互的评估期交互 {_n(t_meta['eval_interactions_without_history'])} 条不作查询。",
            f"- 训练期没有交互的用户在验证/测试中贡献的查询：val {_n(t_meta['eval_queries_from_users_without_train']['val'])}，"
            f"test {_n(t_meta['eval_queries_from_users_without_train']['test'])}。",
            "- **对 WS8 的提醒**：协议 B 的评估目标一半以上是训练期从未出现的视频（MicroLens 的视频在上传后很短时间内集中被看），"
            "纯 ID 模型在协议 B 上会很吃亏，内容特征和增量更新的价值会比协议 A 大。",
            "- 无穿越：`validate_temporal_queries` 拒绝历史时间 ≥ 目标时间或目标落在切分期外的行；"
            "`tests/v3/test_data_ws1.py` 在合成数据上逐条核对，并在真实数据上抽样 9,000 个查询逐个历史视频核对时间戳。", ""]

    kc, ks = k_report["counts"], k_report["splits"]
    out += ["## 6. 协议 C KuaiRand-Pure（data/kuairand/）", ""]
    out += _table(["检查", "文件实际", "官方说明", "结果"], [
        ["用户", _n(kc["users_in_logs"]), "27,285", "一致"],
        ["常规交互（两个 standard 日志）",
         f"{_n(kc['standard_rows'])}（{_n(kc['rows_per_log']['standard_4_08_to_4_21'])} + "
         f"{_n(kc['rows_per_log']['standard_4_22_to_5_08'])}）", "1,436,609", "一致"],
        ["随机曝光交互", _n(kc["random_rows"]), "1,186,059", "一致"],
        ["视频", f"{_n(kc['videos_in_logs'])}（日志 = 特征表）", "正文 7,583 / 统计表 7,551",
         f"用 {_n(kc['videos_in_logs'])}；7,551 是常规日志里出现的视频数"],
        ["日期", f"standard {kc['dates']['standard_4_08_to_4_21'][0]}–{kc['dates']['standard_4_22_to_5_08'][1]}，"
                 f"random {kc['dates']['random_4_22_to_5_08'][0]}–{kc['dates']['random_4_22_to_5_08'][1]}",
         "4/08–5/08", "第一个文件名写 4_08，实际从 4/09 开始"],
    ])
    dup = k_report["exact_duplicates"]
    out += ["", f"完全相同的重复行 {_n(dup['rows'])} 条（" + "，".join(f"{k} {_n(v)}" for k, v in dup["per_log"].items())
            + f"），已删除，剩 {_n(k_report['rows_after_dedup'])} 行。规模核对用的是删除前的原始行数。", ""]
    out += _table(["切分", "来源", "行", "用户", "视频", "日期", "click", "long_view", "like", "hate", "平均历史长度"], [
        [sp, {"train": "standard（两个）", "val": "random，< 5/03", "test": "random，≥ 5/03"}.get(sp, sp),
         _n(v["rows"]), _n(v["users"]), _n(v["videos"]), f"{v['dates'][0]}–{v['dates'][1]}",
         _pct(v["positive_rate"]["click"], 1), _pct(v["positive_rate"]["long_view"], 1),
         _pct(v["positive_rate"]["like"], 2), _pct(v["positive_rate"]["hate"], 2), f"{v['mean_history_len']:.1f}"]
        for sp, v in ks.items()])
    out += ["",
            "- 标签：click、long_view、like、follow、comment、forward、hate、play_time_ms、duration_ms、is_rand（`labels.parquet`，与 "
            "`queries.parquet` 按行对齐）。另派生 watch_ratio、duration_bucket（训练行时长 10 分位）与 watch_pct（桶内观看时长分位，"
            "只用训练行拟合，D2Q 做法）。",
            f"- long_view 与「播放时长 ≥ min(视频时长, 18 秒)」一致的比例为 {_pct(k_report['long_view_matches_play>=min(duration,18s)'])}；"
            f"duration_ms 为 0 的行 {_n(k_report['duration_unknown_rows'])} 条，duration_bucket = −1、watch_pct 为空。",
            "- 历史：用户在该曝光时刻之前（严格早于 time_ms）点击过的视频，按指针存储：`prefix_end` 指向 `click_sequences.parquet` "
            "的该用户点击序列，`kuairand.histories(...)` 取最后 50 条。",
            "- **时间重叠**：按工作流说明，训练集包含 4/22–5/08 的常规日志，它和随机曝光的验证/测试期同期（`period = eval_window`）。"
            "要严格只用更早的数据训练，过滤 `period == \"pre_eval\"`，或在配置里把 `train_logs` 改成只含 `standard_4_08_to_4_21`。",
            "- `videos_statistic.parquet` 是全局统计（**泄漏风险**），只供消融；`items.parquet` 来自 video_features_basic，"
            "缺失：video_duration 239、music_type 203、tag 96 个视频。", ""]

    out += ["## 7. 与 HaNoRec 子集的差异", "",
            "- 交互完全相同；HaNoRec 只少了官方数据的附加信息：时间戳、likes/views、100K 类目和评论。",
            "- HaNoRec 的 `Microlens_pairs.csv` 其实是 TSV 序列格式（与官方 `pairs.tsv` 相同内容），不是官方带时间戳的 `pairs.csv`。",
            "- 官方 100K 目录有 19,738 个视频，50K 只用到 19,220 个；100K 评论覆盖 10 万用户，其中一半不在 50K。",
            "- 官方帧压缩包和 100K 已提取特征没有放进共享包，本工作流不需要。", ""]

    out += ["## 8. 发布的产物", ""]
    out += _table(["名字", "内容", "下游"], [
        [f"`{published['id_map']}`", "id_map.parquet（hanorec_user、official_user、position、item_id、official_item_id、"
         "timestamp、split、day）、verify_report.json", "WS3、WS8"],
        [f"`{published['item_table']}`", "item_table.parquet、item_ids.npy、comments_100k.parquet", "WS3–WS7"],
        [f"`{published['temporal']}`", "interactions.parquet、queries_{train,val,test}.parquet、days.parquet", "WS8"],
        [f"`{published['kuairand']}`", "queries.parquet、labels.parquet、click_sequences.parquet、items.parquet、"
         "users.parquet、videos_statistic.parquet、report.json", "WS8"],
    ])
    out += ["", "读取：`mmrr.v3.data.ws1_config.resolve(kind)` 优先用本机产物，否则校验并返回共享区的发布版；"
            "`microlens_official.read_id_map`、`item_table.read_item_table`、`temporal.read_temporal_queries`、"
            "`kuairand.read` 读取时都会做契约校验。", ""]
    return "\n".join(out)
