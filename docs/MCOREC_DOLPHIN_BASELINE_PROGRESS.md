# MCoRec Dolphin + Qwen Baseline Progress

更新时间：2026-05-16 20:05 HKT

## 目标

在 MCoRec dev set 上测试 Dolphin + Qwen3-ASR baseline 的表现。当前实验使用 MCoRec 数据路径：

```text
/project/mmsense/MCoRec/data-bin/dev
```

baseline 代码路径：

```text
/home/jliaoat/Dolphin/mcorec_qwen_dolphin_baselines
```

完整输出路径：

```text
/project/mmsense/MCoRec/runs/dolphin_qwen_full_dev
```

## 当前 Baseline Pipeline

每个 `session_xxx` 按如下流程处理：

```text
MCoRec session
  -> speakers/spk_*/central_crops/track_*.mp4
  -> Dolphin Inference.py
  -> dolphin_tracks/.../speaker1_est.wav
  -> prepare_dolphin_manifest.py 生成 manifest.jsonl
  -> transcribe_manifest_qwen3_asr.py 调用 Qwen/Qwen3-ASR-0.6B
  -> output_dolphin_qwen_full/spk_*.vtt + qwen.transcripts.jsonl
  -> evaluate_mcorec_official.py 生成 evaluate.log
```

其中：

- `speaker1_est.wav` 是 Dolphin 对每条 face crop track 估计出的目标可见说话人语音。
- `manifest.jsonl` 是给 ASR 的片段任务清单，记录每个待识别音频片段的 `session`、`speaker`、`cluster`、`wav` 路径和起止时间。
- `spk_*.vtt` 是提交给官方 evaluator 的每个 speaker 转写结果。
- `evaluate.log` 记录该 session 的 clustering F1、speaker WER 和 JACER。

## 对原始 Baseline / Dolphin 的修改

### 1. 修复 Dolphin `Inference.py` 的 face alignment 输出不稳定问题

修改文件：

```text
/home/jliaoat/Dolphin/Inference.py
```

备份文件：

```text
/home/jliaoat/Dolphin/Inference.py.bak_20260515_174951
```

问题背景：

`face_alignment` 对某些包含背景干扰的帧，可能返回：

```text
None
[array(68, 2)]
[array(68, 2), array(68, 2)]
```

原代码直接把返回值塞进 landmarks 列表，后续 Numpy 转矩阵时会因为 list 内元素长度不一致而报 ragged array / shape 相关错误。

修改内容：

- 新增 `select_first_landmark(preds)`，只保留检测到的第一个人脸 landmark。
- 没检测到人脸时使用上一帧有效 landmark / face box 兜底。
- crop track 开头如果连续几帧没有检测到人脸，不再直接失败，而是等第一次检测成功后用该结果回填前面的 pending frames。
- landmarks 统一保存为 `(68, 2)`，并兼容旧的 `(1, 68, 2)` 数据形状。

验证：

```text
python -m py_compile /home/jliaoat/Dolphin/Inference.py
```

并已在短视频 smoke test 中成功生成：

```text
speaker1_est.wav
s1.mp4
```

### 2. 修复 ASD frame index 和 crop track 局部时间对齐

修改文件：

```text
/home/jliaoat/Dolphin/mcorec_qwen_dolphin_baselines/scripts/common_mcorec.py
```

备份文件：

```text
/home/jliaoat/Dolphin/mcorec_qwen_dolphin_baselines/scripts/common_mcorec.py.bak_20260515_174951
```

问题背景：

MCoRec 的 ASD/activity frame id 可能是全局 session frame id，而 central crop track 有自己的 `frame_start`。如果直接把 ASD frame 当成 track 内局部 frame 使用，切出来的有效说话片段会错位，进而造成 ASR 输入不对应目标说话区间，WER/JACER 明显偏高。

修改内容：

- 新增 `track_frame_start(entry)` 读取 crop metadata 中的 `frame_start`。
- `active_windows_for_track()` 中将 ASD frame 减去 `frame_start` 后再转换为 track-relative seconds。
- 保留阈值过滤逻辑，只修正时间坐标系。

验证：

```text
python -m py_compile scripts/common_mcorec.py
```

### 3. 修复 speaker 输出不完整导致官方 evaluator 报错

修改文件：

```text
/home/jliaoat/Dolphin/mcorec_qwen_dolphin_baselines/scripts/transcribe_manifest_qwen3_asr.py
```

问题背景：

当某个 speaker 在 manifest 中没有有效片段时，原脚本可能不会为该 speaker 写出 `spk_*.vtt`。官方 evaluator 仍会按 session metadata 期待所有 speaker 的输出，因此可能出现 `KeyError: 'spk_1'` 这类错误。

修改内容：

- 引入 `list_speakers(session_dir)`。
- 输出 speaker 集合改为：metadata 中的 speaker 和 manifest 中 speaker 的并集。
- 对没有片段的 speaker 写出空 VTT，保证 evaluator 输入完整。

验证：

```text
python -m py_compile scripts/transcribe_manifest_qwen3_asr.py
```

### 4. 环境调整

在 `dolphin` conda 环境中补充了 baseline 所需组件：

```text
ffmpeg / ffprobe
qwen-asr
jiwer==3.0.5
webvtt-py
```

安装前保存过 pip freeze：

```text
/home/jliaoat/Dolphin/mcorec_qwen_dolphin_baselines/pip_freeze_before_mcorec_<timestamp>.txt
```

注意：`qwen-asr` 安装过程中调整过部分 Python 依赖，例如 `huggingface_hub`，但 Dolphin smoke test 和后续 session 推理均已成功运行。

## 完整 Dev Set 结果

截至 2026-05-16 20:05 HKT，MCoRec dev set 的 `25 / 25` 个 session 已全部完成完整三阶段：

```text
Dolphin speaker1_est.wav -> Qwen ASR -> official evaluation
```

产物统计：

```text
evaluate.log: 25
speaker1_est.wav: 197
qwen.transcripts.jsonl: 25
```

完整 25 个 session 的平均结果：

| Metric | Value |
|---|---:|
| Average Conversation Clustering F1 | 0.470476 |
| Average Speaker WER | 0.691535 |
| Average JACER | 0.613058 |

逐 session 指标如下：

| Session | Avg Conversation Clustering F1 | Avg Speaker WER | Avg JACER |
|---|---:|---:|---:|
| session_132 | 0.333333 | 0.730150 | 0.698425 |
| session_133 | 0.333333 | 0.702500 | 0.684600 |
| session_134 | 0.333333 | 0.664733 | 0.665717 |
| session_135 | 0.333333 | 0.685520 | 0.682760 |
| session_136 | 0.333333 | 0.678467 | 0.672583 |
| session_137 | 0.571429 | 0.685650 | 0.557125 |
| session_138 | 0.571429 | 0.590633 | 0.509617 |
| session_139 | 0.571429 | 0.587433 | 0.508017 |
| session_140 | 0.571429 | 0.590083 | 0.509342 |
| session_141 | 0.571429 | 0.657280 | 0.548630 |
| session_40 | 0.333333 | 0.657333 | 0.662017 |
| session_41 | 0.333333 | 0.622567 | 0.644633 |
| session_42 | 0.333333 | 0.658517 | 0.662608 |
| session_43 | 0.333333 | 0.672833 | 0.669767 |
| session_44 | 0.333333 | 0.685567 | 0.676133 |
| session_48 | 0.500000 | 0.686233 | 0.620883 |
| session_49 | 0.571429 | 0.584350 | 0.506475 |
| session_50 | 0.571429 | 0.805767 | 0.617183 |
| session_51 | 0.571429 | 0.707417 | 0.568008 |
| session_52 | 0.571429 | 0.809550 | 0.619075 |
| session_53 | 0.571429 | 0.794880 | 0.617430 |
| session_54 | 0.571429 | 0.884380 | 0.662180 |
| session_55 | 0.571429 | 0.730640 | 0.585310 |
| session_56 | 0.500000 | 0.786125 | 0.643062 |
| session_57 | 0.571429 | 0.629760 | 0.534870 |
| **Mean over 25** | **0.470476** | **0.691535** | **0.613058** |

## Slurm 运行记录

原始 12 小时 job：

```text
job id: 1109541
state: TIMEOUT
start: 2026-05-15 18:41:31 HKT
end: 2026-05-16 06:41:44 HKT
completed sessions: 17 / 25
node: gpu32
```

续跑 job：

```text
job id: 1112665
state: COMPLETED
start: 2026-05-16 14:52:15 HKT
end: 2026-05-16 19:32:47 HKT
elapsed: 04:40:32
completed sessions: session_50 to session_57
node: gpu41
```

## 输出位置

每个 session 的结果位于：

```text
/project/mmsense/MCoRec/runs/dolphin_qwen_full_dev/session_xxx
```

官方 evaluator 使用的提交目录位于每个 dev session 下：

```text
/project/mmsense/MCoRec/data-bin/dev/session_xxx/output_dolphin_qwen_full
```

主要日志路径：

```text
/project/mmsense/MCoRec/runs/full_dev_jobs/logs/slurm_seq_1109541.out
/project/mmsense/MCoRec/runs/full_dev_jobs/logs/slurm_resume_1112665.out
/project/mmsense/MCoRec/runs/full_dev_jobs/logs/session_*.prepare.log
/project/mmsense/MCoRec/runs/full_dev_jobs/logs/session_*.qwen.log
```