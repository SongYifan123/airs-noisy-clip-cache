# Course submission format check (2026-12-13)

This revision addresses the stated course requirements: an English ARIS-built paper, a PDF containing complete experimental results, an accessible GitHub code link, and the CVPR 2026 template as the formatting reference.

## Changes

- Moved the three main-paper table captions above their tables. Figure captions remain below figures.
- Added Appendix A with five-seed mean and sample SD for all 56 evaluated condition groups and all five methods (280 accuracy cells).
- Added Appendix B with the separately validation-selected positive-strength results for the same conditions and four cache methods (224 diagnostic cells).
- Linked the complete tables from the results discussion and documented regeneration commands in the README.
- Regenerated the paper PDF, source archive, code/results archive and submission checksums.

The 56 groups cover 42 main-protocol groups (3 datasets, 2 shot counts, 7 distinct clean/noisy conditions) and 14 reduced-validation CIFAR-10 groups. Clean support is shared across noise mechanisms and is not counted twice. The tables summarize all 1,400 confirmatory records; exploratory pilot records are excluded.

## Format and verification

- Official CVPR2026-v1(latex) style and bibliography files are unchanged from the pinned upstream author kit (`12909ae437f6dbc7435069cfdb4ca44c18e6a02f`).
- PDF: 12 US Letter pages (612 × 792 pt): main text/figures pp. 1–7, references p. 8, supplementary tables pp. 9–12. Main text retains the official two-column layout; supplementary tables span the text width.
- Table captions are above tables; figure captions are below figures. The style controls caption formatting and page geometry.
- Tectonic completed without missing references/citations or overfull boxes. All 12 rendered pages were visually inspected for clipping, overlap and unreadable content.
- All 504 added table cells (1,008 displayed mean/SD numbers) were recomputed separately from the per-seed CSV and compared with the generated TeX. The CSV was also matched against the raw JSONL records. Machine-readable verification and source hashes are in `results/supplement_verification.json`.

This is a signed course submission, so the requested author, institution, student ID and class remain. Supplementary pages are included after references to meet the course's single-PDF completeness requirement. This file arrangement is for the course; it does not claim to be a CVPR conference submission package.

The original numerical claim audit concerns the earlier manuscript and main tables. This revision's additional checks are deterministic numerical/format checks, not a new external peer review. Internal ARIS reviews are not course AI-review or teaching-assistant grades. The mixed/negative primary conclusion is unchanged; this revision does not add experimental runs or new significance claims.
