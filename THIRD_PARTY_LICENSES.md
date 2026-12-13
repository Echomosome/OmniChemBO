# Third-Party Datasets & Licenses

OmniChemBO strictly uses **publicly available, openly licensed reaction optimization datasets** for all benchmarks and demonstrations. No private or unpublished wet-lab experimental data are included in this repository.

## 1. EDBO Public Reaction Optimization Datasets (28 Fixed-Substrate Tasks)
- **Source**: B. J. Shields, J. Stevens, J. Li, M. Parasram, F. Damani, J. I. M. Alvarado, J. M. Janey, R. P. Adams, and A. G. Doyle, *Bayesian reaction optimization as a tool for chemical synthesis*, **Nature** 2021, *590*, 89–96.
- **Upstream Repository**: https://github.com/b-shields/edbo
- **Included Files**: Preprocessed fixed-substrate task matrices in `data/edbo_28tasks/` (12 Suzuki–Miyaura, 15 Buchwald–Hartwig aryl amination, 1 direct arylation; 9,379 measured reaction conditions) and reference snapshot in `workbench/fixed_substrate_v6/references/edbo/`.
- **License**: MIT License — see `data/edbo_28tasks/EDBO-LICENSE.txt` and `data/edbo_28tasks/BATCH10-LICENSE.txt`.

## 2. External Amide-Coupling HTE Dataset (418 Held-Out Substrate Pairs)
- **Source**: C. Zhang, Q. Lin, C. Yang, Y. Kong, Z. Yu, and K. Liao, *Chemical Science* 2025, *16*, 11809–11822 (DOI: `10.1039/D5SC03364K`); Open Reaction Database (`ord_dataset-47eaacc46c3a4487bbdf99adb1a15e41`).
- **Upstream Repository**: https://github.com/aichemeco/amide_coupling
- **Download Script**: To keep Git history lightweight, the 17.6 MB raw CSV is not committed directly. Run `python data/external_amide_hte/download_amide_hte.py` to fetch the exact pinned commit and verify its Git blob SHA-1 (`778db5176ed6a1b3b11cbb80da4eacbd40ea74c5`).
- **License**: See `data/external_amide_hte/LICENSE.md`.
