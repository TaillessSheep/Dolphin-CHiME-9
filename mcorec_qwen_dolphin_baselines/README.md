# MCoRec Dolphin + Qwen Baseline Scripts

This directory contains the MCoRec evaluation scripts used for the Dolphin + Qwen3-ASR baseline experiments.

Key files:

- `scripts/prepare_dolphin_manifest.py`: runs or reuses Dolphin outputs, creates ASR segment manifests, and supports `--no_asd`.
- `scripts/common_mcorec.py`: shared MCoRec utilities, including crop-track time alignment and VTT helpers.
- `scripts/transcribe_manifest_qwen3_asr.py`: transcribes manifest segments with Qwen3-ASR and writes MCoRec-compatible VTT outputs.
- `scripts/evaluate_mcorec_official.py`: wrapper around the official MCoRec evaluator.

The modified Dolphin inference file is stored separately at:

```text
dolphin_patch/Inference.py
```

Copy it over the upstream Dolphin `Inference.py` when reproducing the patched run.

The experiment summary is stored at:

```text
docs/MCOREC_DOLPHIN_BASELINE_PROGRESS.md
```
