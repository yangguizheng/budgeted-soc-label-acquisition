# Budgeted Label Acquisition for Multi-Tenant Security Incident Triage

Replication package for the study *"Budgeted Label Acquisition for Multi-Tenant Security Incident Triage: Temporal Recency, Within-Title Selection, and Cumulative Quota Allocation."*

This repository provides:
- Core acquisition policies and unified single-batch / staged allocation algorithms (`src/study_b/policy.py`, `src/study_b/replicate.py`).
- Leakage-free evaluation pipelines for Study A (backlog recency and candidate pool position), Study B (cross-title allocation, within-title exemplar choice, and cumulative staged reviews), and external cross-SOC validation on NAD-CD.
- Active learning uncertainty sampling baselines (`entropy`, `margin`, `least_conf`) and cross-model downstream generalization scripts (`LightGBM`, `XGBoost`, `CatBoost`, `Logistic Regression`, and training-free `Hierarchical Vote`) in `src/study_b/cross_model_al.py`.
- Aggregate result tables (`results/`) and offline scripts to regenerate all figures (`Fig. 1` to `Fig. 7`) and tables (`Table 1` to `Table 11`, `Table S1` to `Table S4`) without requiring raw incident records.

> **Data notice:** Raw incident logs, per-organization predictions, and fitted model binaries are excluded. Obtain the original public benchmarks directly from their official providers:
> - **Microsoft GUIDE:** https://github.com/kdd2025anonymous/GUIDE
> - **NAD-CD (CC BY 4.0, Risto Vaarandi):** https://github.com/ristov/nad-cd

## Repository Structure

```text
budgeted-soc-label-acquisition/
├── src/
│   ├── common/                 # Sampling primitives and support-feature builders
│   ├── study_a/                # Backlog recency, pool-shift, and NAD-CD scripts
│   └── study_b/                # Acquisition policies, staged reviews, audit, and cross-model AL
├── scripts/
│   ├── plot_figures.py         # Regenerates Fig. 1–7 from aggregate CSVs
│   ├── build_tables.py         # Builds Tables 1–11 and S1–S4 from aggregate CSVs
│   └── verify_release.py       # Offline integrity and syntax check
├── results/
│   ├── A/                      # Aggregate Study A metrics and paired bootstrap intervals
│   ├── B/                      # Aggregate Study B metrics, staged reviews, and boundary tests
│   └── cross_model_al/         # Cross-model and uncertainty-sampling aggregate results
├── figures/                    # Vector PDF outputs (Fig1.pdf–Fig7.pdf)
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── README.md
```

## Quick Start (Offline Reproduction of Figures & Tables)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/verify_release.py
python scripts/plot_figures.py
python -c "import sys; sys.path.insert(0, 'scripts'); import build_tables as t; print(len(t.tables), 'tables loaded')"
```

## Full End-to-End Replay (Requires Public Benchmarks)

Download GUIDE and NAD-CD from the links above, then point the following environment variables to your local prepared directories before running the scripts in `src/study_a/` and `src/study_b/`:

```bash
export GUIDE_RAW_DIR=/path/to/guide_raw
export GUIDE_PREPARED_DIR=/path/to/guide_prepared
export OUTPUT_DIR=./outputs
```

## Citation

If you use this code or aggregate results, please cite the accompanying manuscript using `CITATION.cff`.

## License

Code in this repository is released under the MIT License (`LICENSE`). External benchmark data remain governed by their respective licenses (NAD-CD is licensed under CC BY 4.0).
