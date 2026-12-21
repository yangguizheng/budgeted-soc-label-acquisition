"""Offline release verification for syntax, aggregate results, and figures."""
from pathlib import Path
import ast
import sys

ROOT = Path(__file__).resolve().parent.parent

# 1. Parse every Python file for valid syntax
py_files = sorted(ROOT.rglob('*.py'))
for pf in py_files:
    ast.parse(pf.read_text(encoding='utf-8'), filename=str(pf))
print(f'[OK] Syntax check passed for {len(py_files)} Python files.')

# 2. Verify aggregate result files exist and are non-empty
expected = [
    'results/A/paired.csv',
    'results/A/posthoc_bridge.csv',
    'results/A/pool_posthoc.csv',
    'results/B/T_metrics.csv',
    'results/B/T_pairs.csv',
    'results/B/post_metrics.csv',
    'results/B/post_pairs.csv',
    'results/B/adjusted.csv',
    'results/B/S_metrics.csv',
    'results/B/N_metrics.csv',
    'results/cross_model_al/rev_metrics.csv',
    'results/cross_model_al/rev_pairs.csv',
]
for rel in expected:
    p = ROOT / rel
    assert p.exists() and p.stat().st_size > 0, f'Missing or empty: {rel}'
print(f'[OK] All {len(expected)} required aggregate result CSVs present.')

# 3. Verify vector PDF figures exist
for i in range(1, 8):
    fp = ROOT / f'figures/Fig{i}.pdf'
    assert fp.exists() and fp.stat().st_size > 1000, f'Missing or invalid: {fp}'
print('[OK] All 7 vector figures (Fig1.pdf..Fig7.pdf) present.')

# 4. Run summary check on cross-model results if pandas is available
try:
    import pandas as pd
    pm = pd.read_csv(ROOT / 'results/B/post_metrics.csv').set_index(['cohort', 'stage', 'policy'])
    assert int(pm.loc[('T', 'fixed', 'P'), 'orgs']) == 292
    assert int(pm.loc[('V1', 'fixed', 'P'), 'orgs']) == 182
    assert int(pm.loc[('V2', 'fixed', 'P'), 'orgs']) == 86
    rm = pd.read_csv(ROOT / 'results/cross_model_al/rev_metrics.csv')
    assert len(rm.query('scenario=="fixed"')['model'].unique()) == 5
    print('[OK] Aggregate cohort counts and 5-model matrix verified.')
except ImportError:
    print('[SKIP] pandas not installed; skipped CSV content assertions.')

sys.exit(0)
