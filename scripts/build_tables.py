from pathlib import Path
import pandas as pd

figs = [
    'Onboarding label acquisition pipeline and paired evaluation designs. (a) Four-stage operational workflow from an unlabeled tenant backlog to a fixed downstream triage grader with multi-round cumulative label accounting. (b) Controlled pool-position shift at rank M = 100 on the same 30 future queries. (c) Upfront (ten labels at rank 50) versus staged (4 + 3 + 3 across ranks 50, 75, and 100) schedules over three shared query intervals (23,365 queries in Test B).',
    'Study A recency contrast at ten labels across Microsoft GUIDE and external NAD-CD cohorts. (a) Paired macro-F1 differences (Last ten minus First ten, in pp) with 95% cluster bootstrap intervals, contrasting evolving GUIDE workloads against stationary NAD-CD windows. (b) Corresponding shifts in query alert-title (GUIDE) or NIDS-signature (NAD-CD) match coverage.',
    'Study B single-batch performance and backlog-depth scaling in Test B. (a) Complete twelve-policy macro-F1 ranking at M = 100 and k = 10 (n = 292 organizations), separating chronological, geometric diversity, randomized quota, recurrence forecasting, and zero-training cumulative recent quota families. (b) Paired macro-F1 gain of Forecast over randomized Title quota across review cutoffs M in {20, 50, 100} and budgets k in {5, 10, 20}.',
    'Decomposition of single-batch and staged acquisition gains in Test B (Forecast minus each comparator, in pp, with 95% paired bootstrap intervals). (a) One batch of ten labels at rank 100 (8,760 queries). (b) Three staged rounds of 4 + 3 + 3 labels (23,365 pooled queries), showing zero-training Cumulative quota matching Forecast while beating stateless quotas.',
    'Review schedule dynamics and cross-cohort staged replication. (a) Macro-F1 trajectory of Forecast across the three query intervals under upfront (ten at rank 50) versus staged (4 + 3 + 3) schedules in Test B. (b) Pooled staged macro-F1 differences (Forecast minus stateless Title quota and zero-training Cumulative quota) across Test B, Held out, and Test A.',
    'Operational error Pareto frontier and asymmetric cost sensitivity in Test B (M = 100, k = 10). (a) Missed true positives versus false escalations per 1,000 queries across acquisition policies, with a dotted lower-left Pareto frontier connecting Recent / Cumulative quota and Forecast (43.9% fewer misses and 44.5% fewer false escalations than First ten). (b) Expected operational loss L(c) = c * Miss + FalseEsc (Eq. 7) over miss-to-false-escalation cost ratios c in [1, 10].',
    'Cross-model generalization and low-budget active learning uncertainty baselines in Test B (M = 100, k = 10, n = 292 organizations). (a) Pooled macro-F1 across eleven acquisition policies and five distinct downstream classifiers (EpiTA LightGBM, XGBoost, CatBoost, Logistic Regression, and zero-training Hierarchical Vote). (b) Title match coverage versus macro-F1 under the fixed EpiTA grader, explaining why entropy, margin, and least-confidence sampling collapse under a ten-label budget.',
]

highlights = [
    'Decomposes onboarding labeling into recency, quota, and staging decisions.',
    'Within-title recency at fixed quotas adds +1.70 pp macro-F1 and +4.11 pp recall.',
    'Recent quotas beat uncertainty sampling by +11 pp across five classifier families.',
    'Cumulative accounting matches ML forecasting (+1.14 pp over stateless quotas).',
    'External NAD-CD tests map error trade-offs under stationary signature streams.',
]
assert max(map(len, highlights)) <= 85, [(h, len(h)) for h in highlights if len(h) > 85]

def read(path):
    return pd.read_csv('results/' + path + '.csv')

def fmt(x):
    return f'{x:.2f}'.replace('-', '−')

def delta(x):
    return f'{x:+.2f}'.replace('-', '−')

def interval(a, b):
    return f'[{fmt(a)}, {fmt(b)}]'

def ci(t):
    return interval(t.lo, t.hi) if 'lo' in t else interval(t.f1_lo, t.f1_hi)

def dif(t):
    return delta(t.f1) + ' ' + ci(t)

MAIN_TABLE_COUNT = 11
tables = []

def add(cap, width, align, rows, note):
    assert sum(width) == 100 and all(len(r) == len(width) == len(align) for r in rows), (cap, sum(width))
    tables.append((cap, width, align, rows, note))

# Table 1: Related work comparative matrix
add(
    'Comparison of related SOC triage, active learning, and tenant onboarding approaches.',
    [22, 18, 13, 15, 16, 16],
    'llllll',
    [
        ['Study / Paradigm', 'Primary Decision', 'Model Retraining', 'Multi-Tenant Isolation', 'Budget & Staging', 'External Drift Check'],
        ['NoDoze / RapSheet / DEEPCASE', 'Alert prioritization & clustering', 'Batch / graph update', 'Single enterprise', 'Implicit / queue', 'Enterprise logs'],
        ['Guided Response / AACT / AIP', 'Incident grading & action ranking', 'Periodic full refit', 'Shared org history', 'Full history', 'Single platform'],
        ['SOC Active Learning (Doak; Kim)', 'Real-time alert investigation', 'Incremental / HMM', 'Single environment', 'Online per-step', 'Simulated / IDS'],
        ['Stream AL (Zliobaite; Aguiar; Pham)', 'Stream querying under drift', 'Online model update', 'Single data stream', 'Dynamic / latency', 'Synthetic / benchmark'],
        ['SelectNAdapt / Core-Set', 'Few-shot support selection', 'Fine-tuning / batch', 'Single target domain', 'One-shot batch', 'Vision / tabular'],
        ['EpiTA (Yang et al., 2026)', 'Few-label model adaptation', 'None per new tenant', 'Held-out orgs (GUIDE)', 'Fixed earliest k', 'GUIDE Train only'],
        ['This study', 'Backlog label acquisition & timing', 'None (fixed grader)', 'Held-out orgs & events', 'One-batch & staged', 'GUIDE Test + NAD-CD'],
    ],
    'EpiTA fixes acquired support sets to the earliest k incidents and optimizes the adaptation classifier. This study holds the triage classifier fixed and systematically optimizes which incidents are labeled and how budgets are allocated across titles and review rounds.'
)

# Table 2: Formal notation
add(
    'Summary of notation used in the budgeted label acquisition framework.',
    [18, 82],
    'll',
    [
        ['Symbol', 'Definition'],
        ['o, Hₒ(M)', 'Customer organization (tenant) and its visible incident backlog through cutoff second τₘ (Eq. 1), with size n = |Hₒ(M)|'],
        ['Qₒ(M)', 'Evaluation query set of up to q = 30 incidents (10 for low-volume cohorts) arriving strictly after cutoff second τₘ (Eq. 1)'],
        ['j, nⱼ', 'Discrete alert title (or NAD-CD signature) identifier and its observed count in Hₒ(M)'],
        ['k, K', 'Label budget requested in the current review round and cumulative label budget held after the round'],
        ['S, sⱼ', 'Acquired labeled support set and the cumulative number of labeled incidents already acquired for title j'],
        ['p̂ₗ(y | S), mₗ(y), πᵧ', 'Smoothed support target encoding at level l (Eq. 2), matched count for grade y, and global training prevalence'],
        ['vⱼ, wⱼ', 'Nonnegative Poisson recurrence forecast for title j and blended allocation weight in Eq. (3)'],
        ['priorityⱼ, deficitⱼ', 'Diminishing-return forecast priority score (Eq. 3) and exact integer cumulative quota deficit (Eq. 4)'],
        ['π̂ₒ(y), σⱼᵧ²', 'Stratified tenant grade prior estimator and within-title label variance in Eq. (5)'],
        ['TV(p, q), c, L(c)', 'Total variation shift (Eq. 6), miss-to-false-escalation cost ratio, and expected loss per 1,000 queries (Eq. 7)'],
    ],
    'All selection policies observe only unlabeled backlog metadata from Hₒ(M) and previously acquired support counts sⱼ; future queries Qₒ(M) and unacquired grades remain strictly hidden.'
)

# Table 3: Evaluation cohorts
add(
    'Evaluation cohorts across Microsoft GUIDE and external NAD-CD benchmarks at reference cutoffs.',
    [17, 35, 9, 13, 13, 13],
    'llrrrr',
    [
        ['Cohort', 'Data source and evaluation role', 'M', 'Units', 'Queries', 'Positives'],
        ['Held out', 'GUIDE Train, Study A primary (excluded from fitting)', 20, 313, '9,390', '2,371'],
        ['Test A', 'GUIDE Test, independent events (same tenant pool)', 20, 195, '5,850', '1,485'],
        ['Small A', 'GUIDE Train, lower-volume tenants (30 to 49 incidents)', 20, 338, '3,379', 704],
        ['Network A', 'NAD-CD external SOC, first eligible hourly window', 20, '13,145', '394,350', '8,990'],
        ['Test B', 'GUIDE Test, Study B primary (unscored Test events)', 100, 292, '8,760', '1,737'],
        ['Small B', 'GUIDE Train + Test combined (1 to 29 Train incidents)', 20, 234, '2,340', 529],
        ['Network B', 'NAD-CD external SOC, nonoverlapping later window', 100, '13,144', '394,320', '5,609'],
    ],
    'Units count distinct customer organizations for GUIDE and hourly stream windows for NAD-CD. Positives denote TruePositive incidents in GUIDE and important alert groups in NAD-CD. Every row allocates k = 10 requests per unit.'
)

# Table 4: Policy taxonomy
add(
    'Taxonomy of budgeted label acquisition policies across the four operational decision dimensions.',
    [21, 20, 24, 20, 15],
    'lllll',
    [
        ['Policy', 'Backlog Position', 'Cross-Title Allocation', 'Within-Title Choice', 'Multi-Round Accounting'],
        ['First ten / Last ten', 'Earliest / Latest k', 'Unconstrained (chronological)', 'Chronological', 'Stateless'],
        ['Equally spaced / Random', 'Full backlog', 'Implicit (proportional in expectation)', 'Rank-grid / Uniform', 'Stateless'],
        ['Greedy coverage', 'Full backlog', 'Maximize distinct title/detector match', 'First covering case', 'Stateless'],
        ['Farthest-first (k-center)', 'Full backlog', 'Max Hamming distance (title/det/cat)', 'Max distance case', 'Stateless'],
        ['Title quota', 'Full backlog', 'Proportional to remaining title share', 'Uniform random', 'Stateless'],
        ['Stateless recent quota', 'Full backlog', 'Proportional to remaining share (recency tie)', 'Most recent', 'Stateless'],
        ['Cumulative quota', 'Full backlog', 'Integer deficit against total budget K (Eq. 4)', 'Most recent', 'Cumulative'],
        ['Frequency only', 'Full backlog', 'Observed share with 1/(1+3sⱼ) discount', 'New detector, then latest', 'Discounted'],
        ['Forecast', 'Full backlog', '0.8 forecast + 0.2 share with discount (Eq. 3)', 'New detector, then latest', 'Discounted'],
    ],
    'All policies retain every previously acquired label when scoring downstream queries. Only Cumulative quota, Frequency only, and Forecast explicitly account for prior per-title label counts sⱼ when allocating subsequent batches.'
)

# Table 5: Study A results
a = read('A/paired').query('k==10 and model in ["main","signature"] and pair=="latest-earliest"')
coh = {'V1': 'Held out', 'V2': 'Test A', 'V3': 'Small A', 'V4': 'Network A', 'T': 'Test B'}
rows = [['Cohort', 'M', 'Queries', 'First ten', 'Last ten', 'Δ F1 [95% interval]', 'Δ recall']]
for _, t in a.iterrows():
    if t.M == 50:
        continue
    rows.append([coh[t.cohort], t.M, f'{t.queries:,}', fmt(t.f1_r), fmt(t.f1_l), dif(t), delta(t.recall)])
add(
    'Study A: Pooled macro-F1 and positive recall using the first ten versus last ten incidents.',
    [17, 7, 13, 11, 11, 29, 12],
    'lrrrrrr',
    rows,
    'First ten and Last ten report pooled macro-F1 (%). Differences (pp) subtract First ten from Last ten with paired 95% cluster bootstrap intervals. Network A uses signature majority voting and binary importance labels.'
)

# Table 6: Study B main comparison (cleaned: integer Recent/Cumulative quota, plus Farthest-first & Greedy coverage!)
m = read('B/T_metrics').query('scenario=="fixed" and M==100 and k==10 and model=="early" and subset=="all"').set_index('policy')
p = read('B/T_pairs')
main = p.query('scenario=="fixed" and M==100 and k==10 and model=="early" and subset=="all"').set_index('pair')
post = read('B/post_pairs').set_index(['cohort', 'stage', 'pair'])
pm = read('B/post_metrics').set_index(['cohort', 'stage', 'policy'])

def result(x):
    return [fmt(x[k]) for k in ['f1', 'recall', 'miss', 'false', 'hit']]

labels = {
    'earliest': 'First ten',
    'center': 'Farthest-first (k-center)',
    'coverage': 'Greedy coverage',
    'spaced': 'Equally spaced',
    'random': 'Uniform random',
    'balanced': 'Systematic (title-sorted)',
    'latest': 'Last ten',
    'quota': 'Title quota (random within title)',
    'P': 'Forecast',
    'G': 'Rule-based routing',
    'F': 'Frequency only',
    'C': 'Recent / Cumulative quota',
    'Q': 'Stateless recent quota',
}

rows = [['Policy', 'Macro-F1', 'Recall', 'Misses', 'False esc.', 'Match']]
order_t6 = ['earliest', 'center', 'coverage', 'spaced', 'random', 'balanced', 'latest', 'quota', 'P', 'G', 'F', 'C']
for k in order_t6:
    row_src = pm.loc['T', 'fixed', 'C'] if k == 'C' else m.loc[k]
    rows.append([labels[k]] + result(row_src))
add(
    'Study B: Single-batch performance on independent Test B events (M = 100, k = 10, 292 organizations).',
    [35, 13, 12, 13, 14, 13],
    'lrrrrr',
    rows,
    'Macro-F1, true-positive recall, and title match coverage are percentages; misses and false escalations are per 1,000 queries (8,760 queries total, 1,737 positives). Recent / Cumulative quota reports the exact integer-remainder implementation (Eq. 4), which is identical to corrected single-batch recent quota across every organization (see Supplementary Section S4).'
)

# Table 7: Within-title substitution
rows = [['Allocation and within-title rule', 'Macro-F1', 'Match', 'Δ F1 [95% interval]', 'Δ recall']]
for key, l, pair in [
    ('quota', 'Fixed title quota, random cases', None),
    ('R', 'Fixed title quota, latest cases', 'R-quota'),
    ('PR', 'Fixed forecast counts, random cases', None),
    ('P', 'Fixed forecast counts, preferred cases', 'P-PR'),
]:
    x = pm.loc['T', 'fixed', key]
    t = post.loc['T', 'fixed', pair] if pair else None
    rows.append([l, fmt(x.f1), fmt(x.hit), dif(t) if pair else '—', delta(t.recall) if pair else '—'])
add(
    'Controlled within-title exemplar substitution holding per-title label counts fixed in Test B.',
    [34, 12, 11, 29, 14],
    'lrrrr',
    rows,
    'Each paired difference (pp) compares against the random-within-title row immediately above, preserving identical per-title allocations and identical query match coverage (%). Preferred cases select uncovered detectors within each title before taking the latest incident.'
)

# Table 8: Staged reviews
rows = [['Comparator (policy or schedule)', 'Queries', 'F1 (%)', 'Δ F1 [95% interval]', 'Δ recall [95% interval]']]
for key, l in [
    ('quota', 'Title quota (stateless)'),
    ('Q', 'Recent quota (stateless)'),
    ('C', 'Cumulative quota (Eq. 4)'),
    ('F', 'Frequency only'),
]:
    t = post.loc['T', 'all', 'P-' + key]
    rows.append([l, '23,365', fmt(pm.loc['T', 'all', key].f1), dif(t), delta(t.recall) + ' ' + interval(t.rec_lo, t.rec_hi)])
for scenario, ref, label in [
    ('all_stages', 'front', 'Upfront ten at 50 (all rounds)'),
    ('last_stage', 'front', 'Upfront ten at 50 (final round)'),
    ('last_stage', 'fixed', 'Single batch ten at 100 (final)'),
]:
    t = p[(p.scenario == scenario) & (p.pair == 'roll_P-' + ref + '_P')].squeeze()
    x = pm.loc['T', 'all' if scenario == 'all_stages' else 'last', 'P']
    rows.append([label, f'{int(x.queries):,}', fmt(x.f1 - t.f1), dif(t), delta(t.recall) + ' ' + interval(t.recall_lo, t.recall_hi)])
add(
    'Staged three-round review (4 + 3 + 3) in Test B: Forecast minus each policy or schedule comparator.',
    [29, 10, 9, 25, 27],
    'lrrrr',
    rows,
    'F1 (%) reports the comparator macro-F1. Staged Forecast reached 85.42% across all three rounds (23,365 queries) and 85.66% in the final round (8,760 queries). The top four rows isolate the allocation rule under the identical 4 + 3 + 3 schedule; the bottom three rows isolate the schedule under the fixed Forecast policy.'
)

# Table 9 (NEW): Worked example from Test B Org 299 (read directly from verified Study B parquet outputs)
add(
    'Illustrative worked example: Test B Organization 299 at rank M = 100 with k = 10 labels (30 queries: 18 BP, 12 TP).',
    [32, 16, 14, 12, 14, 12],
    'lrrrrr',
    [
        ['Policy', 'Correct / 30', 'TP caught / 12', 'Misses', 'False esc.', 'Title match'],
        ['First ten', '18.0 (60.0%)', '0.0', '12.0', '0.0', '8 / 30'],
        ['Last ten', '18.0 (60.0%)', '12.0', '0.0', '12.0', '20 / 30'],
        ['Uniform random (10-draw mean)', '24.3 (81.0%)', '8.4', '3.6', '2.1', '20.6 / 30'],
        ['Title quota, random (10-draw mean)', '24.3 (81.0%)', '8.4', '3.6', '2.1', '26.0 / 30'],
        ['Fixed title quota, latest (10-draw mean)', '27.0 (90.0%)', '12.0', '0.0', '3.0', '26.0 / 30'],
        ['Recent / Cumulative quota (Eq. 4)', '27.0 (90.0%)', '12.0', '0.0', '3.0', '26 / 30'],
        ['Forecast (Eq. 3)', '27.0 (90.0%)', '12.0', '0.0', '3.0', '26 / 30'],
    ],
    'Organization 299 has 15 distinct alert titles in its 100-incident backlog (half-history total variation distance 0.47). First ten misses all 12 true positives due to stale coverage (8/30); Last ten catches all 12 true positives but triggers 12 false escalations; switching within-title draws from random to latest at fixed coverage (26/30) eliminates all missed attacks.'
)

# Table 10: Boundary evaluation (Small B & Network B)
rows = [['Cohort', 'Policy', 'Macro-F1', 'Recall', 'Misses', 'False esc.', 'Match']]
for key, name in [('S', 'Small B'), ('N', 'Network B')]:
    w = read(f'B/{key}_metrics').query('scenario=="fixed" and k==10 and subset=="all"').set_index('policy')
    for k in ['quota', 'P', 'random', 'latest']:
        rows.append([name, labels[k] if k != 'quota' else 'Title quota'] + result(w.loc[k]))
add(
    'Operational boundary evaluation: low-volume GUIDE tenants (Small B) and external SOC alerts (Network B, NAD-CD).',
    [14, 24, 13, 12, 12, 13, 12],
    'llrrrrr',
    rows,
    'Macro-F1, positive recall, and match coverage (alert title in Small B; NIDS signature in Network B) are percentages; misses and false escalations are per 1,000 queries. Network B evaluates binary alert importance across 394,320 queries (5,609 important).'
)

# Table 11 (NEW): Cross-model generalization + canonical AL uncertainty sampling baselines on Test B
rev_m = pd.read_csv('results/cross_model_al/rev_metrics.csv')
rev_p = pd.read_csv('results/cross_model_al/rev_pairs.csv')
rev_piv = rev_m.query('scenario=="fixed"').pivot(index='policy', columns='model', values='f1')
rev_hit = rev_m.query('scenario=="fixed" and model=="EpiTA_LGBM"').set_index('policy')['hit']
rev_pol_labels = {
    'entropy': 'Entropy (AL)',
    'margin': 'Margin (AL)',
    'least_conf': 'Least-confidence (AL)',
    'earliest': 'First ten',
    'center': 'Farthest-first',
    'coverage': 'Greedy coverage',
    'random': 'Uniform random',
    'latest': 'Last ten',
    'quota': 'Title quota',
    'P': 'Forecast (Eq. 3)',
    'C': 'Recent / Cum. quota (Eq. 4)',
}
rev_order = ['entropy', 'margin', 'least_conf', 'earliest', 'center', 'coverage', 'random', 'latest', 'quota', 'P', 'C']
rows = [['Policy', 'Match', 'EpiTA', 'XGB', 'CatB', 'LogReg', 'Vote']]
for pk in rev_order:
    rows.append([
        rev_pol_labels[pk],
        fmt(rev_hit.loc[pk]),
        fmt(rev_piv.loc[pk, 'EpiTA_LGBM']),
        fmt(rev_piv.loc[pk, 'XGBoost']),
        fmt(rev_piv.loc[pk, 'CatBoost']),
        fmt(rev_piv.loc[pk, 'LogReg']),
        fmt(rev_piv.loc[pk, 'HierarchicalVote']),
    ])
add(
    'Cross-model generalization and low-budget active learning baselines on Test B (M = 100, k = 10, 292 organizations).',
    [32, 10, 12, 11, 11, 12, 12],
    'lrrrrrr',
    rows,
    'Pooled three-class macro-F1 (%) across five downstream classifiers: EpiTA (LightGBM stacker), XGBoost (histogram GBDT), CatBoost (oblivious trees), multinomial Logistic Regression (standardized numeric + one-hot category), and training-free Hierarchical Vote (title, detector, category, tenant majority). Match denotes future query alert-title coverage (%). AL uncertainty baselines select from unlabeled backlog probabilities predicted by the outer-fold base classifier.'
)

# Supplement Tables S1..S4 (indices 11..14)
rows = [['Cohort', 'Rule', 'Pool comparison', 'Δ F1', '95% interval', 'Adjusted interval']]
for _, t in read('A/pool_posthoc').iterrows():
    pool = {'head': 'first', 'tail': 'last', 'span': 'spread'}
    rows.append([coh[t.cohort], {'random': 'Uniform', 'quota': 'Quota'}[t.rule],
                 pool[t.left].capitalize() + ' − ' + pool[t.right], delta(t.delta), ci(t), interval(t.adjlo, t.adjhi)])
add(
    'Moving a candidate pool of 20 incidents at rank 100 with ten labels.',
    [14, 14, 22, 9, 19, 22],
    'lllrrr',
    rows,
    'Macro-F1 differences in percentage points. Pointwise and Bonferroni-adjusted limits (divisor 12) use the same 20,000 paired bootstrap resamples.'
)

rows = [['Comparator', 'Δ F1', '95% interval', 'Adjusted interval']]
for _, t in read('B/adjusted').iterrows():
    k = t.pair[2:]
    lbl = 'Stateless recent quota (original)' if k == 'Q' else labels.get(k, k)
    rows.append([lbl, delta(t.f1), ci(main.loc[t.pair]), ci(t)])
add(
    'Forecast minus each of eight prespecified comparators in Test B (M = 100, k = 10).',
    [34, 14, 25, 27],
    'lrrr',
    rows,
    'Macro-F1 differences in percentage points. Adjusted limits use 20,000 paired resamples with a Bonferroni divisor of 8 (nominal 99.375% per interval); the primary pointwise interval uses 5,000 resamples.'
)

rows = [['Cohort', 'N', 'Recent − random', 'Forecast − quota', 'Forecast − cumulative']]
for s in ['T', 'V1', 'V2']:
    rows.append([coh[s], int(pm.loc[s, 'fixed', 'P'].orgs)] +
                [dif(post.loc[s, r, k]) for r, k in [('fixed', 'R-quota'), ('all', 'P-quota'), ('all', 'P-C')]])
add(
    'Cross-cohort replication of one-batch within-title substitution and staged allocation.',
    [13, 6, 27, 26, 28],
    'lrrrr',
    rows,
    'N counts organizations. Recent minus random holds per-title counts fixed at rank 100 (one batch); the final two columns pool all three stages (4 + 3 + 3). Entries are macro-F1 differences (pp) with paired 95% intervals.'
)

rows = [['Cohort', 'Stateless recent', 'Cumulative', 'Δ F1 [95% interval]', 'Δ recall [95% interval]']]
for s in ['T', 'V1', 'V2']:
    z = post.loc[s, 'all', 'C-Q']
    rows.append([coh[s], fmt(pm.loc[s, 'all', 'Q'].f1), fmt(pm.loc[s, 'all', 'C'].f1),
                 dif(z), delta(z.recall) + ' ' + interval(z.rec_lo, z.rec_hi)])
add(
    'Cumulative minus stateless round-specific recent quota over three staged reviews.',
    [13, 16, 14, 28, 29],
    'lrrrr',
    rows,
    'Pooled macro-F1 (%) across three rounds and paired differences (pp). Both policies select the most recent eligible incidents within each title and retain all prior verdicts for grading; they differ only in whether prior label counts sⱼ are credited when computing the next round allocation.'
)
