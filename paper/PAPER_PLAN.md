# Paper Plan

Working title: Class Mass and Label Noise in Training-Free CLIP Adaptation.
Type: empirical mechanism study for an AIRS course assignment, formatted with the official CVPR 2026 author kit. Maximum main text: 8 pages; references additional. Author information is supplied by the student. The institution is Beijing University of Posts and Telecommunications, School of Artificial Intelligence.

## Narrative and claim-evidence mapping

C1 (exact algebra, independently check): raw/global confidence normalization is a scalar alpha change; class normalization changes relative observed-class mass. Evidence: equations, equality invariant, singleton behavior.

C2 (needs formal measurements): tests whether and under which conditions class normalization changes accuracy under corrupted support labels. Evidence: all three admitted datasets, five seeds, all prespecified noise/shot conditions. No universal improvement claim.

C3 (diagnostic, not causal accuracy theorem): restoring nominal class mass can restore erroneous voting mass. Let p_c be the observed class proportion, R_c the class-mean reliability, q_c the reliability-weighted wrong-label fraction within class. The class-minus-global wrong-mass difference is -Cov_p(R,q)/E_p(R). Verify algebra and compare diagnostics to measured accuracy; do not equate wrong nominal mass with query-dependent errors.

## Sections and budget

Abstract: 180-220 words; concrete question, fixed protocol, strongest measured result, bounded implication. Write final after measurements.

1. Introduction (~0.8 page): few labels can be wrong; confidence-weighted caches exist; the focused question is class-mass restoration. State three contributions: precise comparison, algebraic diagnostic, reproducible CPU study. Hero figure compares uniform/global/class weighting in the same noisy observed class.

2. Related work (~0.8 page): frozen CLIP adaptation; Tip-Adapter and dynamic caches; noisy support learning; confidence-weighted NtUA. Distinguish our observed-label static protocol from online pseudo-label adaptation and trained prompt methods. No claims of first confidence-weighted cache or state of the art.

3. Cache weighting and mass analysis (~1.4 pages): notation, margin reliability, three weight rules, raw/global scale equivalence, observed singleton fact, mass identity and short derivation, limits of nominal-mass reasoning.

4. Experimental protocol (~1 page): data splits and source versions; extra clean validation budget; exact-count corruption and semantic map; deterministic crop deviation from original cache; CPU timing; statistical unit; exploratory/formal separation; primary contrast.

5. Results and mechanism analysis (~2 pages): full primary comparison and confidence intervals; three-dataset curves; global/class/shuffle controls; strictly-positive-alpha and two-validation-label results; wrong-mass identity; failure classes. Include every prespecified condition even when unfavorable.

6. Discussion, limitations and reproducibility (~0.6 page): teacher bias, synthetic noise, clean validation assumptions, CLIP pretraining overlap, absence of full eleven-dataset reproduction, public code availability status, actual ARIS workflow disclosure.

7. Conclusion (~0.2 page): strongest supported takeaway with scope, no promises of universal robustness.

Target about 7 pages plus references. Use the space required by evidence, without padding to exactly eight pages.

## Figures and tables

- Figure 1: small vector schematic of class mass; deterministic toy values explicitly labeled as a schematic, not benchmark results.
- Figure 2: accuracy vs support-label noise, one panel per dataset, 16-shot symmetric setting, mean and seed standard deviation.
- Figure 3: class-minus-global nominal erroneous mass vs class-minus-global accuracy; distinguish datasets/conditions and label it observational.
- Table 1: primary seed-level paired contrasts for class vs uniform and class vs global; mean, SD and 95% t interval over five seeds.
- Table 2: clean and high-noise accuracy for 4/16 shots on all datasets; main methods and shuffled control.
- Table 3: positive-alpha and two-clean-validation-label analyses on CIFAR-10, plus selected-zero fraction.

All numeric tables and plots must be generated from saved JSONL, not typed from memory. Full condition-level results belong in CSV and the code package if page pressure requires a compact main table.

## Citation plan

CLIP (ICML 2021); Tip-Adapter (ECCV 2022); TraNFS (CVPR 2022); prompt-tuning robustness (ICCV 2023); TDA (CVPR 2024); NtUA (BMVC 2024); CIFAR report (2009); EuroSAT (2019); ARIS software repository. Verify publisher metadata before building references.bib. Do not substitute the older Tip-Adapter preprint metadata for the ECCV version.

## Review status

Method proposal: initial REVISE, then READY (same-family provisional). Outline and algebra need focused review. Formal results are still pending; all empirical statements above are planned questions, not established results.

## Outline review revisions
All page allocations include figures/tables; prioritize main contrast and accuracy curves, target six-to-eight body pages without padding. Both extensions passed the accuracy-independent compute gate. The primary estimand is CIFAR-10 16-shot symmetric 20/40/60% noise, average paired differences within seed first, then five-seed summaries. The ideal algebra assumes a positive mean above the float32 numerical floor. Class normalization restores observed counts, not equal class totals or clean class balance. Full raw reviewer response is retained in ARIS traces.
