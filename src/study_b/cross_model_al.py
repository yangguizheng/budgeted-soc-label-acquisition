"""Cross-model generalization and active learning baseline experiments on exact Test B (M=100, k=10).

Runs strictly leak-free across all 5 outer folds (fold 0..4) without modifying
any baseline study files:
1. Canonical Active Learning Uncertainty Sampling baselines under the fixed
   EpiTA (LightGBM stacker) grader on Test B:
   - Single batch (M=100, k=10; 292 orgs, 8,760 queries): entropy, margin, least_conf
   - Staged 3-round (4+3+3; 292 orgs, 23,365 queries): entropy, margin, least_conf
   - Reproduces original earliest, latest, quota, P, C exactly to verify alignment.
2. Cross-Model Downstream Classifier Generalization on Test B (M=100, k=10):
   - EpiTA (LightGBM stacker, exact saved snap{f}_early.txt)
   - XGBoost (XGBClassifier, tree_method='hist', trained on same outer-fold episodes)
   - CatBoost (CatBoostClassifier, oblivious trees, trained on same outer-fold episodes)
   - LogisticRegression (StandardScaler + OneHot(cat) multinomial linear model)
   - HierarchicalVote (zero-training local majority vote: title -> det -> cat -> org)

Outputs written to study_b/outputs/cross_model_al/ and results/cross_model_al/.
"""
import json
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path('.').resolve()))
from policy import (
    data, windows, features, Batch, draw, center, coverage_order,
    R3, F, MS,
)
from audit import exact as exact_stateless_quota
from replicate import adjust as replicate_adjust

# Reuse exact outer-fold base probability loader for outer-fold training episodes
sys.path.insert(0, str(R3.parent.resolve()))
import replay as replay_mod
replay_mod.C = R3
r3_probs = replay_mod.probs
hierarchical_vote = replay_mod.match
KS = replay_mod.KS
SEED = replay_mod.SEED

OUT = Path('outputs/cross_model_al')
SUM = Path('results/cross_model_al')
OUT.mkdir(exist_ok=True)
SUM.mkdir(exist_ok=True)

POLICIES = [
    'earliest', 'center', 'coverage', 'random', 'latest',
    'quota', 'entropy', 'margin', 'least_conf', 'P', 'C',
]
AL_POLS = ['entropy', 'margin', 'least_conf']


def select_uncertainty(p_sub, rem, mode, avail_idx):
    """Select top-rem most uncertain unlabeled incidents from avail_idx.
    Ties broken deterministically by most recent index (-idx).
    """
    pr = np.clip(p_sub[avail_idx], 1e-12, 1.0)
    if mode == 'entropy':
        score = -(pr * np.log(pr)).sum(axis=1)  # higher = more uncertain
    elif mode == 'margin':
        sp = np.sort(pr, axis=1)
        score = -(sp[:, -1] - sp[:, -2])        # smaller margin => higher score
    elif mode == 'least_conf':
        score = -pr.max(axis=1)                 # lower max prob => higher score
    else:
        raise ValueError(mode)
    order = np.lexsort((-avail_idx, -score))
    return avail_idx[order[:rem]]


def choose_policy(b, p_hist, pol, k, r=0, prev=()):
    """Unified leak-free policy dispatcher matching baseline study exact rules."""
    prev_arr = np.asarray(prev, dtype=int)
    avail = np.ones(b.n, dtype=bool)
    avail[prev_arr] = False
    left = np.flatnonzero(avail)
    rem = k - len(prev_arr)
    if pol == 'C':
        return replicate_adjust(b, 'C', k, prev)
    if pol in AL_POLS:
        new = select_uncertainty(p_hist, rem, pol, left)
        return np.r_[prev_arr, new]
    return b.choose(pol, k, r, prev)


def build_outer_train_episodes(f):
    """Exact replica of study_a_dev/replay.py episode matrix Z[0] (early)."""
    X = data('snap')
    folds = X.fold.to_numpy()
    tr = folds != f
    pool = sorted(X.loc[tr, 'OrgId'].unique())
    valid = set(np.random.default_rng(SEED).choice(pool, len(pool) // 10, replace=False))
    p = r3_probs('snap', f, folds)
    y = X.y.to_numpy()
    prior = np.bincount(y[tr], minlength=3) / tr.sum()
    cat_vocab = pd.Index(sorted(X.loc[tr, 'cat'].unique()))
    X['cat'] = cat_vocab.get_indexer(X.cat)
    keys = X[['title', 'det', 'cat']].to_numpy(dtype='int64')
    scale = np.ones((len(X), 2), dtype=np.float32)
    ent = X.filter(regex='^ent_').to_numpy(dtype=np.float32)
    cats = np.eye(X.cat.max() + 1 + int(X.cat.min() < 0), dtype=np.float32)
    ts = X.ts_first.to_numpy()
    groups = X.groupby('OrgId', sort=True).indices

    neighbors = {}
    windows_tr = {}
    for m in MS:
        profiles, mixes, win = [], [], {}
        for o, ix in groups.items():
            if len(ix) < m + 30:
                continue
            end = np.searchsorted(ts[ix], ts[ix[m - 1]], side='right')
            h, q = ix[:end], ix[end:end + 30]
            win[o] = (h, q)
            z = ent[h]
            profiles.append(np.r_[cats[keys[h, 2]].mean(0), (z / np.maximum(1, z.sum(1, keepdims=True))).mean(0)])
            if o in pool:
                mixes.append(np.bincount(y[ix], minlength=3) / len(ix))
        orgs = np.array(list(win))
        train_mask = np.isin(orgs, pool)
        A = np.array(profiles)
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        sim = A @ A[train_mask].T
        sim[orgs[:, None] == orgs[train_mask][None, :]] = -np.inf
        top = np.argsort(-sim, axis=1, kind='stable')[:, :20]
        neighbors[m] = dict(zip(orgs, np.asarray(mixes)[top].mean(1)))
        windows_tr[m] = win

    Z_list, T_list, val_list = [], [], []
    for m in MS:
        for o, (h, q) in windows_tr[m].items():
            if o not in pool:
                continue
            for k in KS:
                z = np.arange(len(h))
                Z_list.append(features(h, q, z[None, :k], keys, y, p, prior, neighbors[m][o], scale)[0])
                T_list.append(y[q])
                val_list.extend([o in valid] * len(q))
    Z = np.concatenate(Z_list, axis=0)
    T = np.concatenate(T_list)
    val = np.array(val_list, dtype=bool)
    return Z, T, val


def fit_alt_models(Z, T, val, f):
    """Fit XGBoost, CatBoost, and LogisticRegression on outer training fold f."""
    X_tr, y_tr = Z[~val], T[~val]
    X_va, y_va = Z[val], T[val]

    # 1. XGBoost (histogram multiclass trees)
    xgb_mod = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        eval_metric='mlogloss',
        tree_method='hist',
        max_depth=6,
        learning_rate=0.08,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=25,
        random_state=SEED + f,
        n_jobs=4,
    )
    xgb_mod.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    # 2. CatBoost (oblivious symmetric trees, native categorical on col 35)
    X_tr_cb = pd.DataFrame(X_tr)
    X_va_cb = pd.DataFrame(X_va)
    X_tr_cb[35] = X_tr_cb[35].astype(int)
    X_va_cb[35] = X_va_cb[35].astype(int)
    cb_mod = CatBoostClassifier(
        loss_function='MultiClass',
        depth=6,
        learning_rate=0.08,
        iterations=350,
        early_stopping_rounds=25,
        random_seed=SEED + f,
        thread_count=4,
        verbose=0,
    )
    cb_mod.fit(X_tr_cb, y_tr, eval_set=(X_va_cb, y_va), cat_features=[35], verbose=False)

    # 3. Multinomial Logistic Regression (pure non-tree linear model)
    num_cols = [c for c in range(38) if c != 35]
    pre = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), [35]),
    ])
    lr_mod = Pipeline([
        ('pre', pre),
        ('clf', LogisticRegression(max_iter=300, C=1.0, random_state=SEED + f)),
    ])
    lr_mod.fit(X_tr, y_tr)

    return {'XGBoost': xgb_mod, 'CatBoost': cb_mod, 'LogReg': lr_mod}


def cm_row(tr, pr):
    return np.bincount(tr * 3 + pr, minlength=9)


def run_fold(f):
    t0 = time.time()
    print(f'[fold {f}] building outer training episodes...', flush=True)
    Z, T, val = build_outer_train_episodes(f)
    print(f'[fold {f}] episodes {Z.shape}, val={val.sum()}, fitting alt models...', flush=True)
    alt_models = fit_alt_models(Z, T, val, f)
    del Z, T, val
    print(f'[fold {f}] alt models trained in {time.time() - t0:.1f}s', flush=True)

    # Load exact Test B fold data matching r5 run.py
    d = data('snap')
    train = d[d.fold != f].reset_index(drop=True)
    x = pd.read_parquet('cache/T.parquet').query('fold==@f').reset_index(drop=True)
    assert not set(train.OrgId) & set(x.OrgId)

    voc = {}
    for col in F:
        c = train[col].value_counts()
        voc[col] = pd.Index(sorted(c[c >= (1 if col == 'cat' else 10)].index))
    enc = pd.DataFrame({c: voc[c].get_indexer(x[c]).astype('int32') for c in F})
    base = lgb.Booster(model_file=str(R3 / f'snap_{f}.txt'))
    p = base.predict(enc, num_threads=1)
    stack = lgb.Booster(model_file=str(R3 / f'snap{f}_early.txt'))
    rec = lgb.Booster(model_file=f'cache/rec{f}.txt')

    a = x[F].copy()
    a['cat'] = enc.cat
    a = a.to_numpy(int)
    y = x.y.to_numpy(int)
    scale = np.ones((len(y), 2), np.float32)
    prior = np.bincount(train.y, minlength=3) / len(train)
    trcat = voc['cat'].get_indexer(train.cat)
    trlab = train.y.to_numpy()
    ts = x.ts_first.to_numpy()

    ncat = len(voc['cat']) + int(a[:, 2].min() < 0)
    cats_eye = np.eye(ncat)

    def build_ref(m):
        profiles, mix = {}, {}
        for org, h, q, ix in windows(train, m):
            profiles[org] = cats_eye[trcat[h]].mean(0)
            mix[org] = np.bincount(trlab[ix], minlength=3) / len(ix)
        for org, h, q, ix in windows(x, m):
            profiles[org] = cats_eye[a[h, 2]].mean(0)
        ids = np.array(sorted(profiles))
        A = np.array([profiles[i] for i in ids])
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        mask = np.isin(ids, sorted(mix))
        sim = A @ A[mask].T
        sim[ids[:, None] == ids[mask][None, :]] = -np.inf
        idx = np.argsort(-sim, axis=1, kind='stable')[:, :20]
        labels = np.stack([mix[i] for i in ids[mask]])
        return dict(zip(ids, labels[idx].mean(1)))

    refs100 = build_ref(100)
    refs50 = build_ref(50)
    blocks50 = list(windows(train, 50))
    mat50 = np.stack([cats_eye[trcat[w]].mean(0) for _, w, _, _ in blocks50])
    mat50 /= np.linalg.norm(mat50, axis=1, keepdims=True)
    mix50 = np.stack([np.bincount(trlab[ix], minlength=3) / len(ix) for _, _, _, ix in blocks50])

    def neighbor(org, h, m):
        if m == 75:
            prof = cats_eye[a[h, 2]].mean(0)
            sim = (prof / np.linalg.norm(prof)) @ mat50.T
            return mix50[np.argsort(-sim, kind='stable')[:20]].mean(0)
        return (refs100 if m == 100 else refs50)[org]

    rows = []
    # Single-batch evaluation across ALL 5 downstream classifiers (M=100, k=10)
    w100 = list(windows(x, 100, span=30))
    for o, h, later, ix in w100:
        q = later[:30]
        nbr = neighbor(o, h, 100)
        b = Batch(a[h], o, rec)
        p_h = p[h]
        dec = [(pol, r) for pol in POLICIES for r in range(10 if pol in ('quota', 'random') else 1)]
        idx = np.stack([choose_policy(b, p_h, pol, 10, r) for pol, r in dec])
        u = features(h, q, idx, a, y, p, prior, nbr, scale)
        flat = u.reshape(-1, 38)
        hits = (u[:, :, 28] > 0).sum(axis=1)
        tr_y = y[q]

        flat_cb = pd.DataFrame(flat)
        flat_cb[35] = flat[:, 35].astype(int)
        preds_dict = {
            'EpiTA_LGBM': stack.predict(flat, num_threads=1).argmax(1).reshape(len(dec), len(q)),
            'XGBoost': alt_models['XGBoost'].predict(flat).reshape(len(dec), len(q)),
            'CatBoost': alt_models['CatBoost'].predict(flat_cb).ravel().astype(int).reshape(len(dec), len(q)),
            'LogReg': alt_models['LogReg'].predict(flat).reshape(len(dec), len(q)),
            'HierarchicalVote': hierarchical_vote(u),
        }
        for model_name, pr_mat in preds_dict.items():
            for j, (pol, r) in enumerate(dec):
                cm = cm_row(tr_y, pr_mat[j])
                rows.append(('fixed', o, f, 100, 10, model_name, pol, r, len(tr_y), int(hits[j]), *cm))

        # Staged 3-round (4+3+3) AL uncertainty sampling check under EpiTA_LGBM
        ends = [np.searchsorted(ts[h], ts[h[rr - 1]], side='right') for rr in [50, 75, 100]]
        prev_al = {}
        for j_st, (when, kk) in enumerate([(50, 4), (75, 7), (100, 10)]):
            hh = h[:ends[j_st]]
            qq = h[ends[j_st]:ends[j_st + 1]] if j_st < 2 else q
            bh = Batch(a[hh], o, rec)
            dec_st = [(pol, r) for pol in (AL_POLS + ['C', 'P', 'quota']) for r in range(10 if pol == 'quota' else 1)]
            idx_list = []
            for pol, r in dec_st:
                old = prev_al.get((pol, r), np.empty(0, int))
                chosen = choose_policy(bh, p[hh], pol, kk, r, old)
                prev_al[(pol, r)] = chosen
                idx_list.append(chosen)
            if len(qq):
                nb_st = neighbor(o, hh, when)
                u_st = features(hh, qq, np.stack(idx_list), a, y, p, prior, nb_st, scale)
                pr_st = stack.predict(u_st.reshape(-1, 38), num_threads=1).argmax(1).reshape(len(dec_st), len(qq))
                hits_st = (u_st[:, :, 28] > 0).sum(axis=1)
                tr_st = y[qq]
                for j, (pol, r) in enumerate(dec_st):
                    cm = cm_row(tr_st, pr_st[j])
                    rows.append(('roll', o, f, when, kk, 'EpiTA_LGBM', pol, r, len(tr_st), int(hits_st[j]), *cm))

    cols = ['scenario', 'org', 'fold', 'M', 'k', 'model', 'policy', 'draw', 'queries', 'hit'] + [f'c{i}' for i in range(9)]
    df = pd.DataFrame(rows, columns=cols)
    df.to_parquet(OUT / f'rev_T{f}.parquet', index=False)
    print(f'[fold {f}] SAVED {len(df)} rows in {time.time() - t0:.1f}s', flush=True)
    return len(df)


def metrics_from_cm(z):
    c = z.reshape(*z.shape[:-1], 3, 3)
    row_s = c.sum(-1)
    col_s = c.sum(-2)
    n = row_s.sum(-1)
    tp = c.diagonal(axis1=-2, axis2=-1)
    f1 = (200 * tp / np.maximum(row_s + col_s, 1)).mean(-1)
    rec = 100 * tp[..., 2] / np.maximum(row_s[..., 2], 1)
    miss = 1000 * (row_s[..., 2] - tp[..., 2]) / n
    false_e = 1000 * (col_s[..., 2] - tp[..., 2]) / n
    acc = 100 * tp.sum(-1) / n
    return np.stack([f1, rec, miss, false_e, acc], axis=-1)


def summarize():
    df = pd.concat([pd.read_parquet(OUT / f'rev_T{f}.parquet') for f in range(5)], ignore_index=True)
    cm_cols = [f'c{i}' for i in range(9)]
    rows, pair_rows = [], []

    for (scen, mod), g in df.groupby(['scenario', 'model']):
        n = g.org.nunique()
        rng = np.random.default_rng(20261219)
        w = rng.multinomial(n, [1 / n] * n, 5000).astype(float)
        est, bs = {}, {}
        for pol, s in g.groupby('policy'):
            a = s.groupby(['org', 'draw'])[cm_cols + ['hit']].sum().values.reshape(n, -1, 10)
            z = a[:, :, :9]
            m = metrics_from_cm(z.sum(0))
            est[pol] = m.mean(0)
            bs[pol] = metrics_from_cm((w @ z.reshape(n, -1)).reshape(5000, -1, 9)).mean(1)
            q_cnt = int(z[:, 0].sum())
            hit_pct = 100 * a[:, :, -1].sum() / z.sum()
            rows.append([scen, mod, pol, n, q_cnt, *m.mean(0), hit_pct])

        for lhs, rhs in [('C', 'earliest'), ('C', 'entropy'), ('C', 'margin'), ('C', 'least_conf'),
                         ('C', 'coverage'), ('C', 'random'), ('C', 'quota'), ('C', 'latest'), ('C', 'P')]:
            if lhs not in est or rhs not in est:
                continue
            dif = est[lhs] - est[rhs]
            b_dif = bs[lhs] - bs[rhs]
            lo, hi = np.percentile(b_dif[:, 0], [2.5, 97.5])
            r_lo, r_hi = np.percentile(b_dif[:, 1], [2.5, 97.5])
            pair_rows.append([scen, mod, f'{lhs}-{rhs}', *dif, lo, hi, r_lo, r_hi])

    m_df = pd.DataFrame(rows, columns=['scenario', 'model', 'policy', 'orgs', 'queries', 'f1', 'recall', 'miss', 'false', 'accuracy', 'hit'])
    p_df = pd.DataFrame(pair_rows, columns=['scenario', 'model', 'pair', 'f1', 'recall', 'miss', 'false', 'accuracy', 'lo', 'hi', 'rec_lo', 'rec_hi'])
    m_df.to_csv(SUM / 'rev_metrics.csv', index=False)
    p_df.to_csv(SUM / 'rev_pairs.csv', index=False)

    print('\n=== SANITY CHECK vs. Published Table 6 (EpiTA_LGBM fixed) ===')
    t6 = m_df.query('scenario=="fixed" and model=="EpiTA_LGBM"').set_index('policy')
    for k, exp in [('earliest', 77.24), ('latest', 84.74), ('quota', 85.23), ('P', 86.57), ('C', 87.00)]:
        print(f'  {k:12s} got={t6.loc[k, "f1"]:.2f}%  expected~{exp:.2f}%')

    print('\n=== CROSS-MODEL RESULTS (fixed M=100, k=10, Test B) ===')
    piv = m_df.query('scenario=="fixed"').pivot(index='policy', columns='model', values='f1')
    print(piv.loc[[p for p in POLICIES if p in piv.index]].round(2).to_string())

    print('\n=== UNCERTAINTY SAMPLING & STAGED RESULTS (EpiTA_LGBM) ===')
    print(m_df.query('model=="EpiTA_LGBM"').sort_values(['scenario', 'f1'], ascending=[True, False]).round(2).to_string(index=False))

    print('\n=== PAIRED C - comparator (95% CI, Test B fixed) ===')
    print(p_df.query('scenario=="fixed"')[['model', 'pair', 'f1', 'lo', 'hi', 'recall']].round(2).to_string(index=False))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'summarize':
        summarize()
    else:
        with ProcessPoolExecutor(max_workers=5) as ex:
            list(ex.map(run_fold, range(5)))
        summarize()
