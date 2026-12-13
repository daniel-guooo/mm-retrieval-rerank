# 在旧 EC2 上运行 Qwen shortlist 微调

两个训练组都从已有的 `SFT random · seed 2025` 开始，使用同一份 6,651 对数据。每个训练样本给两个候选各做一次前向。两组都用 batch 1、梯度累积 8、学习率 2e‑5、seed 2025 和一轮训练。区别在损失。 `shortlist-sft` 分别用正例的 Yes、负例的 No 做交叉熵，`pairwise` 直接推动正例的 Yes–No 分差高于负例。

主对照固定为上一轮验证集的 5,000 人 LightGBM Top‑20。每个方案都输出 Qwen 独立重排、固定 20% Qwen 名次融合、按用户配对置信区间，以及原 CLIP 是否召回和训练频率分组。独立测试留给冻结的方案。

## 1. 在本机上传

从本地 `mm-retrieval-rerank` 目录执行。沿用之前定义的 `$Key` 和 `$Ec2`，如果实例重新启动过，先核对公网 IP。

```powershell
$Bundle = (Resolve-Path .\outputs\stage4\mmrr-shortlist-qwen-v1.tar.gz).Path
ssh -o IdentitiesOnly=yes -i $Key $Ec2 'mkdir -p ~/mmrr-work/shortlist-qwen-v1'
if ($LASTEXITCODE -ne 0) { throw 'SSH 登录失败' }
scp -o IdentitiesOnly=yes -i $Key $Bundle "${Ec2}:~/mmrr-work/shortlist-qwen-v1/"
if ($LASTEXITCODE -ne 0) { throw '上传失败' }
ssh -o IdentitiesOnly=yes -i $Key $Ec2
```

如果新 PowerShell 窗口里变量为空，用本地项目的实际路径和 EC2 地址重建。

```powershell
$Project = '<本地项目文件夹>'
$Key = Join-Path $Project '<你的 EC2 密钥>.pem'
$Ec2 = 'ubuntu@<EC2 公网地址>'
Set-Location -LiteralPath (Join-Path $Project 'mm-retrieval-rerank')
```

## 2. 在旧 EC2 试跑两个目标

```bash
tmux new -A -s shortlist-qwen-v1
cd "$HOME/mmrr-work/shortlist-qwen-v1"
tar -xzf mmrr-shortlist-qwen-v1.tar.gz

# 使用旧训练时的 data 目录，也就是 microlens 的上一层
export MMRR_DATA_ROOT="$HOME/mmrr-work/data"
ls "$MMRR_DATA_ROOT/microlens/Microlens_titles.csv"
nvidia-smi
bash scripts/run_shortlist_qwen.sh smoke
```

如果上一轮用的是不同的数据目录，设置 `MMRR_DATA_ROOT` 为上次的路径。可用 `find "$HOME/mmrr-work" /mnt -name Microlens_titles.csv 2>/dev/null` 定位。脚本默认用旧仓库的 `.venv/bin/python` 和 `~/mmrr-work/outputs/final/sft_random_2025/adapter`。模型继续用原 Hugging Face 缓存和固定 revision，也可把 `MMRR_QWEN_MODEL` 设为已有快照目录。

试跑对两个目标各更新两步，并给各自的 adapter 评分 8 个用户。看见两组试跑评分文件各有 8 行，再开始正式实验。

## 3. 正式训练、评分和评估

```bash
cd "$HOME/mmrr-work/shortlist-qwen-v1"
mkdir -p "$HOME/mmrr-work/outputs/shortlist_qwen_v1"
set -o pipefail
bash scripts/run_shortlist_qwen.sh all 2>&1 | tee -a "$HOME/mmrr-work/outputs/shortlist_qwen_v1/run.log"
```

用 Ctrl+B 再按 D 退出 tmux，登录后用 `tmux attach -t shortlist-qwen-v1` 查看进度。已有完整 checkpoint 的训练可以直接重跑同一条命令，程序会恢复。模型已保存时跳过该组训练，评分会验证和复用完成的分片。如果在第一个 checkpoint 保存之前中断，可用新的 `MMRR_RUN` 目录重开一个实验。若训练日志已经完整，也可单独执行 `bash scripts/run_shortlist_qwen.sh evaluate`。

每个完整 GPU 评分文件应有 648 行。评估分母仍是全部 5,000 人。结束后在 `~/mmrr-work/outputs/shortlist_qwen_v1/val` 查看各组 `metrics.json`、`paired-vs-lightgbm.json`、`paired-vs-original.json`，以及比较两个损失目标的 `paired-objective.json`。

## 4. 打包结果并下载

在 AWS 终端执行：

```bash
WORK="$HOME/mmrr-work"
tar -czf "$WORK/shortlist_qwen_v1_results.tar.gz" \
  -C "$WORK/outputs/shortlist_qwen_v1" \
  val score-shortlist-sft/scores.jsonl score-shortlist-sft/scores.meta.json \
  score-pairwise/scores.jsonl score-pairwise/scores.meta.json \
  shortlist-sft/metrics.json pairwise/metrics.json
```

回本机 PowerShell 下载：

```powershell
scp -o IdentitiesOnly=yes -i $Key "${Ec2}:~/mmrr-work/shortlist_qwen_v1_results.tar.gz" "$Project"
```
