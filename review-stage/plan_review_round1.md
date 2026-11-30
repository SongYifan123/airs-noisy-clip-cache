# ARIS research-refine review, round 1

2026-11-29. Reviewer task: `/root/aris_plan_review` (fresh context).
Requested model/effort: gpt-6-astra / xhigh. Reported identity: Codex, GPT-6-based; exact serving variant not exposed. Independence: same-family. Acceptance: provisional. This is an internal methodological review, not the course's grading review.

## Verdict returned

REVISE, score 7.10/10. The project is appropriate for a one-month CPU-only course paper. Blockers concern experimental interpretation and protocol completeness, not model complexity. No human-curated calibration set supplied.

## Findings returned

1. Raw reliability and globally normalized reliability are identical predictor families after alpha rescaling. With g=N/sum(r), global weights g*r at alpha equal raw weights r at alpha*g. A shared finite alpha grid can confound scale with mechanism. Uniform attenuation is also ordinary Tip-Adapter with a rescaled alpha.
2. Class normalization preserves nominal pre-kernel observed-class mass. It does not preserve query-dependent evidence. Within each class the relative weights are already r_i/r_j under both raw and class-normalized schemes. The distinct intervention restores each observed class's nominal mass.
3. A singleton observed class has normalized weight exactly one. A wholly mislabeled observed class retains its total erroneous nominal mass. Nominal one-shot sampling before corruption does not imply one observed sample per class afterwards.
4. Eight clean validation examples per class exceed a four-shot noisy support budget. Both budgets must be stated explicitly.
5. Confidence-weighted CLIP caches are prior art: NtUA (BMVC 2024) https://bmva-archive.org.uk/bmvc/2024/papers/Paper_66/paper.pdf. Exact class-normalization novelty was not established.
6. No implemented leakage or experimental gain was established in this review; the protocol specification was incomplete.

## Required revisions returned

- Collapse raw/global confidence into a numerical scale-equivalence diagnostic and retain global, class-normalized, shuffled-class weights, uniform Tip-Adapter and zero-shot as the comparison set.
- Draw balanced support before corruption; change an exact rounded count; symmetric replacement excludes the original label; semantic transitions come from fixed class-text neighbors. Do not repair counts after corruption. Preserve clean truth only for the generator and diagnostics.
- Make validation disjoint and budgets explicit; add a nested two-label validation condition on CIFAR-10. Tune separately for each method/condition using validation only. Development pilots must use training-derived queries; different seeds on the official test set would not undo development leakage.
- Report the full alpha grid including zero, fallback frequency and a separately validation-selected strictly-positive-alpha analysis. Do not discard alpha-zero cases. Add weighted erroneous-label mass after forming the weights.
- Measure CPU throughput, project total extraction cost, and extract only needed training images. Use a fixed compute gate independent of accuracy for secondary datasets. Reuse similarities and evaluate only selected hyperparameters on test queries.
- Freeze a modest primary contrast: average paired accuracy difference against uniform Tip-Adapter across predefined nonzero symmetric noise rates at 16 shots on CIFAR-10. Seeds, not correlated noise conditions, are the replication unit. Report each paired seed difference and mean/spread. Negative results remain valid.

## Hypotheses explicitly not established

CLIP margins identify corrupt labels; restoring class mass improves predictions; benefits survive smaller validation budgets and positive-alpha selection; full experiments fit CPU budget. All require measurements.

## Strongest reviewer objection

The proposal may be a class-dependent rescaling of an existing confidence-weighted cache. Extra clean validation labels, a finite alpha grid and an alpha-zero escape hatch can make selection/scaling look like robustness.

## Owner response

Accepted all six revisions. Configs and implementation are being revised before any official-test experiment. Initial model-only CPU witness: 16 image tensors -> (16,512) embeddings in 1.319 seconds, including first forward; this is not sustained real-image throughput or a classification result.
