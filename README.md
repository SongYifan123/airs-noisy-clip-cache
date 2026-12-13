# Class Mass and Label Noise in Training-Free CLIP Adaptation

> **课程论文：[在线阅读 PDF](https://github.com/SongYifan123/airs-noisy-clip-cache/blob/main/paper/main.pdf) · [下载论文](https://raw.githubusercontent.com/SongYifan123/airs-noisy-clip-cache/main/paper/main.pdf)**
>
> 论文源码与图表位于 [`paper/`](paper/)，复现步骤和实验说明见下文。

An AIRS course research project built with the [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) Codex workflow. The base cache equation comes from [Tip-Adapter (ECCV 2022)](https://github.com/gaopengcuhk/Tip-Adapter). This project studies whether restoring observed-class cache mass helps confidence-weighted adaptation under mislabeled support data. It does not claim to invent confidence weighting or reproduce the original Tip-Adapter benchmark in full.

## Environment

Tested on macOS x86_64, Python 3.11.9, CPU only. No paid API is used. Install the exact versions in `requirements.txt`. PyTorch 2.2.2 needs NumPy 1.x in this environment.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/bootstrap.py --upstream --weights --datasets cifar10 cifar100 eurosat
```

If the Hugging Face domain is unreachable, add `--mirror https://hf-mirror.com` to the bootstrap invocation. Every dataset file and CLIP checkpoint is verified against a fixed SHA256; dataset revisions are recorded in `configs/data-lock.json`. Third-party source is downloaded separately rather than redistributed here.

## Checks and exploratory run

```sh
.venv/bin/python scripts/smoke.py
.venv/bin/python scripts/prepare_features.py --config configs/pilot.json --dataset cifar10
.venv/bin/python scripts/evaluate.py --config configs/pilot.json --dataset cifar10
```

The pilot uses queries held out from the training split. It does not use the official test set. Feature extraction is resumable; subsequent experiments reuse the saved unit-length vectors. Result files are immutable: a second evaluation requires a new `--output` filename.

## Confirmatory experiments

```sh
.venv/bin/python scripts/prepare_features.py --config configs/main.json --dataset cifar10
.venv/bin/python scripts/evaluate.py --config configs/main.json --dataset cifar10
.venv/bin/python scripts/evaluate.py --config configs/main.json --dataset cifar10 --val-per-class 2 --output results/main_val2_cifar10.jsonl
```

Repeat the first two commands with `--dataset cifar100` and `--dataset eurosat` for the admitted extensions. For EuroSAT, the entire 27,000-image RGB pool is split 80/20 by class with seed 718; this intentionally differs from the published split packaged by the timm dataset export. CIFAR uses its original train/test split.

## Protocol and interpretation

- Five paired support/noise seeds; 4/16 support images per clean class before corruption; 0/20/40/60% support-label noise.
- Eight clean validation examples per class, plus a primary-dataset two-example analysis. These labels are additional to the noisy support budget.
- Exact-count symmetric and fixed text-neighbor noise. No post-corruption rebalancing using clean truth.
- Zero-shot CLIP, uniform Tip-Adapter, global normalization, class normalization and within-class shuffled weights.
- The full alpha grid allows a return to zero-shot predictions. Separate validation-selected positive-alpha results expose this fallback.
- Raw and globally normalized reliability are scale-equivalent after alpha rescaling; a numerical invariant verifies this instead of counting them as distinct mechanisms.
- One deterministic CLIP center crop per cache image. The original Tip-Adapter uses augmented cache construction; absolute accuracies must not be presented as an exact reproduction of its published tables.
- Main contrast and resource gates were fixed in `refine-logs/EXPERIMENT_PLAN.md` before official-test evaluation.

The primary replication unit is the seed, not correlated noise levels or test images. Negative and mixed findings are retained. Raw classification results live under `results/`; exploratory runs are explicitly labeled. The English paper uses the official CVPR 2026 author kit, pinned to `12909ae437f6dbc7435069cfdb4ca44c18e6a02f`.

## ARIS evidence

ARIS Codex skills are pinned at `0a6382cd10d4507d9b5ae60b6884fbd6a15c8ece`. The project uses method refinement, experiment planning, execution and paper workflows. `docs/ARIS_WORKFLOW.md` records the workflow and initial objections; the revised protocol resolved them before formal evaluation. Internal Codex reviews are same-family provisional reviews and do not represent the course's AI or teaching-assistant grades.

## Acknowledgements

CLIP and Tip-Adapter provide the frozen encoder and baseline formulation; dataset creators provide CIFAR and EuroSAT. Their work must be cited in derived reports. The local ARIS installation, downloaded data, weights and feature caches are excluded from the code release.

Regenerate outputs after experiments with `scripts/report_results.py` and `scripts/audit_experiments.py`. The complete CSV includes 1,050 main-protocol records and 350 reduced-validation records, distinguished by `validation_per_class`.

## Paper format and complete results

The course PDF contains **7 pages of main text, 1 page of references, and 4 clearly marked supplementary pages** in the same file. It uses the official CVPR 2026 style and bibliography files, US Letter paper, the two-column main layout, table captions above tables and figure captions below figures. It is a named course submission; the author and course identifiers are retained.

Appendix A reports all 56 evaluated condition groups (both shot counts, both noise mechanisms and both validation budgets where evaluated), including all five methods. Appendix B reports the separately validation-selected positive-strength diagnostics for all 56 groups. Every cell is a five-seed mean and sample standard deviation. Clean-support conditions are shared by the two noise mechanisms and listed once. Per-seed records and selected parameters remain available in the CSV and JSONL files.

To regenerate just the complete-result supplement from the saved records and compile the paper:

```sh
python3 scripts/supplement_results.py
tectonic -X compile paper/main.tex --keep-logs
python3 scripts/package_submission.py
```

`scripts/report_results.py` also regenerates the supplement when rebuilding all figures and tables. The format and numerical checks for this revision are documented in [`docs/FORMAT_CHECK.md`](docs/FORMAT_CHECK.md).

## Download measured results

Raw experimental records are available directly in [`results/`](results/). Download the [code and results archive](submission/code_release.zip) or clone this repository to reproduce the tables and figures. Main, reduced-validation and exploratory records are included; exploratory records are labeled separately.
