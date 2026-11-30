# Local CPU experiment environment

Date: 2026-11-29. Host: macOS 14.6.1 x86_64; 12 logical CPUs; CUDA false; MPS false.
User-authorized resource: this machine only; no paid API or rented GPU.
Environment: project `.venv`, CPython 3.11.9; torch 2.2.2 and torchvision 0.17.2; numpy 1.26.4. NumPy <2 is required by the installed PyTorch binary. Requirements: `requirements.txt`.

Documented numerical/import invocation:

```sh
.venv/bin/python scripts/smoke.py
```

Observed first witness: `WITNESS [2, 4, 6, 6] cpu torch=2.2.2 torchvision=0.17.2`; original cache formula, exact corruption and class mass passed. Added scale-equivalence/singleton checks require recheck after the latest edit.

Model invocation: `scripts/prepare_features.py` verifies the official ViT-B/32 SHA256 before loading. Weight file: `weights/ViT-B-32.pt`, about 338 MiB. A model-only witness encoded a 16-image zero batch to (16,512) in 1.319 seconds, including the first forward. This is not sustained dataset throughput.

Once CIFAR-10 is downloaded, documented end-to-end invocation:

```sh
.venv/bin/python scripts/prepare_features.py --config configs/pilot.json --dataset cifar10
.venv/bin/python scripts/evaluate.py --config configs/pilot.json --dataset cifar10
```

Fresh agent-follows-doc verification is pending until this path is stable and the data prerequisite is satisfied. Do not claim environment handoff certification yet.

Network ledger: GitHub required an escalated sparse checkout. Toronto CIFAR download succeeded in connecting but is throttled near 0.1 MiB/s; full archive not yet obtained. Hugging Face mirror connections timed out under sandbox and are being tested once with escalation. Preserve partial official downloads for resume; do not report incomplete archives as usable data.

## Stable handoff verification (run these verbatim, once)
Prerequisites are now present: pinned CIFAR-10 parquet files and completed official-test feature cache. The formal runner may be extracting a different dataset; these checks only read the primary cache.

```sh
.venv/bin/python scripts/smoke.py
.venv/bin/python scripts/check_handoff.py
.venv/bin/python scripts/evaluate.py --config configs/pilot.json --dataset cifar10 --output tmp/handoff_pilot.jsonl
```
Expected: WITNESS/PASS; HANDOFF_WITNESS; COMPLETE handoff_pilot.jsonl. The last invocation creates a disposable exploratory output; do not alter the command if it fails.

## Fresh verification completed
2026-11-29: task /root/aris_environment_handoff ran all three stable-handoff commands verbatim once, exit0 for each. Observed WITNESS/PASS, HANDOFF_WITNESS and COMPLETE handoff_pilot.jsonl seconds=0.7. This supersedes the earlier pending notes; no execution discrepancy was found. Scope: environment and cached pilot path, not complete scientific acceptance.
