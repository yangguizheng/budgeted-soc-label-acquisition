"""Direction B (Round 2): Active Onboarding Label Selection with Downstream EpiTA (PROTOCOL_baseline.md)."""
import argparse
import json
import os
import time
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

SRC_DIR = os.environ.get("GUIDE_PREPARED_DIR", "data/guide_prepared")
OUT_DIR = os.environ.get("OUTPUT_DIR", "outputs/pilot")
KS = [5, 10, 20]
EPI_KS = [5, 10, 20, 50]
RAND_DRAWS = 5


def eval_metrics(y_true, y_pred, orgs):
    f1s = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    recs = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    df = pd.DataFrame({"o": orgs, "ok": (y_true == y_pred).astype(float)})
    return {
        "macro_f1": float(f1s.mean() * 100),
        "f1_bp": float(f1s[0] * 100),
        "f1_fp": float(f1s[1] * 100),
        "f1_tp": float(f1s[2] * 100),
        "rec_tp": float(recs[2] * 100),
        "acc_per_org": float(df.groupby("o")["ok"].mean().mean() * 100),
    }


def select_stratified_random(titles, k, rng):
    """Stratified random sampling proportional to title frequency (without replacement)."""
    n = len(titles)
    if k >= n:
        return np.arange(n)
    uniq, inv, cnts = np.unique(titles, return_inverse=True, return_counts=True)
    # Fractional allocation proportional to count
    exact = cnts * (k / n)
    alloc = np.floor(exact).astype(int)
    rem = k - alloc.sum()
    if rem > 0:
        frac = exact - alloc
        # Break ties randomly
        order = np.argsort(-(frac + rng.uniform(0, 1e-9, len(frac))))
        for idx in order[:rem]:
            if alloc[idx] < cnts[idx]:
                alloc[idx] += 1
    chosen = []
    for u_idx, a in enumerate(alloc):
        if a > 0:
            members = np.where(inv == u_idx)[0]
            chosen.append(rng.choice(members, size=int(a), replace=False))
    chosen = np.concatenate(chosen)
    if len(chosen) < k:
        left = np.setdiff1d(np.arange(n), chosen)
        chosen = np.concatenate([chosen, rng.choice(left, size=k - len(chosen), replace=False)])
    return chosen[:k]


def select_coverage(titles, dets, cats, k):
    """Greedy 1-per-title -> 1-per-det -> 1-per-cat coverage (matching R1)."""
    n = len(titles)
    if k >= n:
        return np.arange(n)
    t_u, t_inv = np.unique(titles, return_inverse=True)
    d_u, d_inv = np.unique(dets, return_inverse=True)
    c_u, c_inv = np.unique(cats, return_inverse=True)
    t_cnt = np.bincount(t_inv)[t_inv]
    d_cnt = np.bincount(d_inv)[d_inv]
    c_cnt = np.bincount(c_inv)[c_inv]
    cov = np.zeros(n, dtype=int)  # 0=none, 1=cat, 2=det, 3=title
    sel = []
    used = np.zeros(n, dtype=bool)
    for _ in range(k):
        # Gain of picking i: sum over all j of max(level(i,j) - cov[j], 0)
        # Fast exact computation by unique groups:
        # Since n per org is moderate (median 75, max ~14k), compute group gains
        g_t = np.bincount(t_inv, weights=np.maximum(3 - cov, 0), minlength=len(t_u))
        g_d = np.bincount(d_inv, weights=np.maximum(2 - cov, 0), minlength=len(d_u))
        g_c = np.bincount(c_inv, weights=np.maximum(1 - cov, 0), minlength=len(c_u))
        # Upper-bound fast score (exact when title->det->cat is hierarchical, which it is)
        score = g_t[t_inv] + 1e-4 * g_d[d_inv] + 1e-8 * g_c[c_inv]
        score[used] = -1.0
        best = int(np.argmax(score))
        sel.append(best)
        used[best] = True
        cov = np.maximum(cov, np.where(t_inv == t_inv[best], 3, np.where(d_inv == d_inv[best], 2, np.where(c_inv == c_inv[best], 1, 0))))
    return np.array(sel, dtype=int)


def select_fw_dru(titles, dets, cats, probs, k):
    """Proposed FW-DRU: Frequency-Weighted Diminishing-Return Uncertainty acquisition."""
    n = len(titles)
    if k >= n:
        return np.arange(n)
    unc = 1.0 - probs.max(axis=1)  # uncertainty in [0, 2/3]
    t_u, t_inv = np.unique(titles, return_inverse=True)
    d_u, d_inv = np.unique(dets, return_inverse=True)
    c_u, c_inv = np.unique(cats, return_inverse=True)
    # Precompute total uncertainty mass per group
    u_t = np.bincount(t_inv, weights=unc, minlength=len(t_u))
    u_d = np.bincount(d_inv, weights=unc, minlength=len(d_u))
    u_c = np.bincount(c_inv, weights=unc, minlength=len(c_u))
    cnt_t = np.zeros(len(t_u), dtype=np.float64)
    cnt_d = np.zeros(len(d_u), dtype=np.float64)
    cnt_c = np.zeros(len(c_u), dtype=np.float64)
    used = np.zeros(n, dtype=bool)
    sel = []
    for _ in range(k):
        # Marginal gain of adding one more label to each group: w_l * U_l / (c_l + 1)
        # Plus small tie-breaker favoring the most uncertain incident within the winning group
        score = (
            1.0 * (u_t[t_inv] / (cnt_t[t_inv] + 1.0))
            + 0.5 * (u_d[d_inv] / (cnt_d[d_inv] + 1.0))
            + 0.25 * (u_c[c_inv] / (cnt_c[c_inv] + 1.0))
            + 1e-4 * unc
        )
        score[used] = -1.0
        best = int(np.argmax(score))
        sel.append(best)
        used[best] = True
        cnt_t[t_inv[best]] += 1.0
        cnt_d[d_inv[best]] += 1.0
        cnt_c[c_inv[best]] += 1.0
    return np.array(sel, dtype=int)


def build_epita_features_for_support(sup_df, qry_df, qry_base, nbr_prior_map, prior, k_val):
    """Compute exact 38 EpiTA episode features for query rows given arbitrary selected support set."""
    # Pre-aggregate support counts at 4 levels: org, cat, det, title
    n_q = len(qry_df)
    out = np.zeros((n_q, 38), dtype=np.float32)
    out[:, 0:3] = qry_base
    out[:, 3] = float(k_val)

    # Level count lookup helper
    col_offset = 4
    for cols in [["OrgId"], ["OrgId", "cat_code"], ["OrgId", "det"], ["OrgId", "title"]]:
        # Count per class 0,1,2
        grp = sup_df.groupby(cols + ["y"]).size().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
        q_keys = qry_df[cols].copy()
        merged = q_keys.merge(grp, left_on=cols, right_index=True, how="left").fillna(0.0)
        cnts = merged[[0, 1, 2]].to_numpy(dtype=np.float64)
        tot = cnts.sum(axis=1, keepdims=True)
        sm = (cnts + prior[None, :]) / (tot + 1.0)
        out[:, col_offset:col_offset + 3] = cnts
        out[:, col_offset + 3:col_offset + 4] = tot
        out[:, col_offset + 4:col_offset + 7] = sm
        col_offset += 7

    # Neighbor prior (3), cat_code (1), n_alerts (1), n_rows (1) -> 4 + 28 + 6 = 38
    nbr = np.vstack([nbr_prior_map.get(int(o), prior) for o in qry_df["OrgId"].values])
    out[:, 32:35] = nbr
    out[:, 35] = qry_df["cat_code"].values
    out[:, 36] = qry_df["n_alerts"].values
    out[:, 37] = qry_df["n_rows"].values
    return out


def c6_support_match(sup_df, qry_df, prior):
    """Exact C6 hierarchical support matching (title -> det -> cat -> org)."""
    n_q = len(qry_df)
    pred = np.full(n_q, -1, dtype=int)
    for cols in [["OrgId", "title"], ["OrgId", "det"], ["OrgId", "cat_code"], ["OrgId"]]:
        grp = sup_df.groupby(cols + ["y"]).size().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
        maj = grp.to_numpy().argmax(axis=1)  # ties broken BP(0), FP(1), TP(2)
        maj_s = pd.Series(maj, index=grp.index, name="maj")
        m = qry_df[cols].merge(maj_s, left_on=cols, right_index=True, how="left")["maj"].to_numpy()
        fill = (pred < 0) & (~np.isnan(m))
        pred[fill] = m[fill].astype(int)
    pred[pred < 0] = int(np.argmax(prior))
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", choices=["A", "B"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    def log(*a):
        print(f"[B-{args.partition}-s{args.seed}]", *a, f"({time.time()-t0:.1f}s)", flush=True)

    split = json.load(open(f"{SRC_DIR}/data/org_split.json"))
    inc = pd.read_parquet(f"{SRC_DIR}/data/incidents.parquet")
    inc = inc[~inc["OrgId"].isin(set(split["lock"]))].copy().reset_index(drop=True)
    inc["y"] = inc["grade"].map({"BenignPositive": 0, "FalsePositive": 1, "TruePositive": 2}).astype(int)
    inc["cat_code"] = inc["cat"].astype("category").cat.codes.astype("int64")

    dev_orgs = np.array(sorted(split["dev"]))
    new_orgs = set(np.random.default_rng([args.seed, 7 if args.partition == "A" else 8]).permutation(dev_orgs)[args.seed::5].tolist())
    is_new = inc["OrgId"].isin(new_orgs).values
    pool = inc.index[~is_new].values
    prior = np.bincount(inc.loc[pool, "y"].values, minlength=3) / len(pool)

    feats = [c for c in inc.columns if c not in ("OrgId", "IncidentId", "grade", "y", "ts_first", "det", "title", "cat", "cat_code")]
    lgb_params = dict(
        objective="multiclass", num_class=3, learning_rate=0.1, num_leaves=127,
        min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
        max_cat_threshold=64, cat_l2=10, cat_smooth=10, num_threads=args.threads,
        seed=args.seed, verbose=-1, deterministic=True, force_row_wise=True,
    )

    def halves(idx):
        o = inc.loc[idx].sort_values("ts_first", kind="stable")
        rank = o.groupby("OrgId").cumcount()
        half = o["OrgId"].map(o["OrgId"].value_counts()) // 2
        first = rank.values < half.values
        return o.index[first].values, o.index[~first].values, rank.loc[o.index[first]].values

    def base_X(train_idx):
        X = inc[feats].copy()
        X["det"], X["title"] = inc["det"], inc["title"]
        X["cat"] = inc["cat_code"]
        for c in ["det", "title"]:
            vc = inc.loc[train_idx, c].value_counts()
            X[c] = X[c].where(X[c].isin(set(vc[vc >= 10].index)), -1).astype("int64")
        return X

    def fit_lgb(X, y_s, train_idx, cat_cols, va_idx=None):
        if va_idx is None:
            tr = np.array(train_idx)
            r = np.random.default_rng(args.seed).random(len(tr))
            va, tr = tr[r < 0.1], tr[r >= 0.1]
        else:
            tr, va = np.array(train_idx), np.array(va_idx)
        dtr = lgb.Dataset(X.loc[tr], y_s.loc[tr], categorical_feature=cat_cols, free_raw_data=False)
        dva = lgb.Dataset(X.loc[va], y_s.loc[va], categorical_feature=cat_cols, reference=dtr)
        return lgb.train(lgb_params, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])

    # 1. Train EpiTA base model (4-fold OOF on pool + full pool for new orgs)
    log("Training EpiTA base model (4-fold OOF + full pool)...")
    pool_orgs = inc.loc[pool, "OrgId"].unique()
    ofold = dict(zip(pool_orgs, np.random.default_rng([args.seed, 11]).integers(0, 4, len(pool_orgs))))
    fold_of = inc.loc[pool, "OrgId"].map(ofold).values
    base = np.zeros((len(inc), 3), dtype=np.float64)
    for f in range(4):
        tr_p, te_p = pool[fold_of != f], pool[fold_of == f]
        Xf = base_X(tr_p)
        mf = fit_lgb(Xf, inc["y"], tr_p, ["det", "title", "cat"])
        base[te_p] = mf.predict(Xf.loc[te_p], num_iteration=mf.best_iteration)
    X_full = base_X(pool)
    m_base = fit_lgb(X_full, inc["y"], pool, ["det", "title", "cat"])
    base[is_new] = m_base.predict(X_full.loc[is_new], num_iteration=m_base.best_iteration)

    # 2. Neighbor profiles (same as EpiTA)
    log("Building neighbor profiles and EpiTA episodes...")
    cat_cols_oh = [c for c in inc.columns if c.startswith("catc_")]
    ent_cols = [c for c in inc.columns if c.startswith("ent_")]
    def org_profiles(idx_arr):
        df = inc.loc[idx_arr]
        C_oh = np.eye(len(cat_cols_oh), dtype=np.float64)[np.clip(df["cat_code"].values, 0, len(cat_cols_oh) - 1)]
        W = df[ent_cols].to_numpy(dtype=np.float64)
        W = W / np.maximum(1.0, W.sum(axis=1, keepdims=True))
        M = np.hstack([C_oh, W])
        grp = pd.DataFrame(M, index=df["OrgId"].values).groupby(level=0).mean()
        norms = np.maximum(np.linalg.norm(grp.values, axis=1, keepdims=True), 1e-12)
        return grp.index.values, grp.values / norms

    pool_org_cnts = inc.loc[pool, "OrgId"].value_counts()
    t50 = set(pool_org_cnts[pool_org_cnts >= 50].index.tolist())
    t50_idx = pool[inc.loc[pool, "OrgId"].isin(t50).values]
    H_t50, E_t50, rank_t50 = halves(t50_idx)
    H_new, E_new, rank_new = halves(inc.index[is_new].values)

    t50_ids, t50_profs = org_profiles(H_t50)
    t50_mix = inc.loc[t50_idx].groupby(["OrgId", "y"]).size().unstack(fill_value=0).reindex(index=t50_ids, columns=[0, 1, 2], fill_value=0)
    t50_mix = (t50_mix.values / np.maximum(1, t50_mix.values.sum(axis=1, keepdims=True)))

    # Leave-one-out neighbor prior for t50
    sim_t50 = t50_profs @ t50_profs.T
    np.fill_diagonal(sim_t50, -2.0)
    top20_t50 = np.argsort(-sim_t50, axis=1)[:, :20]
    nbr_t50 = {int(o): t50_mix[top20_t50[i]].mean(axis=0) for i, o in enumerate(t50_ids)}

    # Neighbor prior for new orgs
    new_ids, new_profs = org_profiles(H_new)
    sim_new = new_profs @ t50_profs.T
    top20_new = np.argsort(-sim_new, axis=1)[:, :20]
    nbr_new = {int(o): t50_mix[top20_new[i]].mean(axis=0) for i, o in enumerate(new_ids)}

    # 3. Train EpiTA stacker on simulated episodes of t50 (org-level early stopping)
    H_t50_df = inc.loc[H_t50, ["OrgId", "cat_code", "det", "title", "y"]].copy()
    H_t50_df["rank"] = rank_t50
    E_t50_df = inc.loc[E_t50, ["OrgId", "cat_code", "det", "title", "y", "n_alerts", "n_rows"]].copy()
    E_t50_base = base[E_t50]

    Z_list, Y_list, O_list = [], [], []
    for k in EPI_KS:
        sup_k = H_t50_df[H_t50_df["rank"] < k]
        Zk = build_epita_features_for_support(sup_k, E_t50_df, E_t50_base, nbr_t50, prior, k)
        Z_list.append(Zk)
        Y_list.append(E_t50_df["y"].values)
        O_list.append(E_t50_df["OrgId"].values)
    Z_all = pd.DataFrame(np.vstack(Z_list))
    Y_all = pd.Series(np.concatenate(Y_list))
    O_all = np.concatenate(O_list)

    val_orgs = set(np.random.default_rng(args.seed).choice(t50_ids, size=max(1, len(t50_ids) // 10), replace=False).tolist())
    is_val = np.isin(O_all, list(val_orgs))
    log("Training EpiTA stacker...")
    m_stack = fit_lgb(Z_all, Y_all, np.where(~is_val)[0], [35], va_idx=np.where(is_val)[0])

    # 4. Evaluate acquisition policies on new orgs using BOTH EpiTA and C6!
    log("Evaluating acquisition policies on new orgs...")
    H_new_df = inc.loc[H_new, ["OrgId", "cat_code", "det", "title", "y"]].copy()
    H_new_df["pos"] = np.arange(len(H_new))
    E_new_df = inc.loc[E_new, ["OrgId", "cat_code", "det", "title", "y", "n_alerts", "n_rows"]].copy()
    H_new_base = base[H_new]
    E_new_base = base[E_new]
    yE = E_new_df["y"].values
    oE = E_new_df["OrgId"].values

    # Pre-group H_new_df by org (already sorted by ts_first!)
    H_groups = {int(o): g for o, g in H_new_df.groupby("OrgId", sort=False)}

    # Precompute ordered selections up to max(KS)=20 for deterministic policies
    max_k = max(KS)
    det_sel = {"earliest": {}, "entropy": {}, "coverage": {}, "FW_DRU": {}}
    for o, g in H_groups.items():
        n_o = len(g)
        pos = g["pos"].values
        probs = H_new_base[pos]
        t_arr = g["title"].values
        d_arr = g["det"].values
        c_arr = g["cat_code"].values
        ent = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)
        det_sel["earliest"][o] = np.arange(min(max_k, n_o))
        det_sel["entropy"][o] = np.argsort(-ent, kind="stable")[:min(max_k, n_o)]
        det_sel["coverage"][o] = select_coverage(t_arr, d_arr, c_arr, min(max_k, n_o))
        det_sel["FW_DRU"][o] = select_fw_dru(t_arr, d_arr, c_arr, probs, min(max_k, n_o))

    res = {"partition": args.partition, "seed": args.seed, "n_new_orgs": len(new_orgs), "by_k": {}}

    for k in KS:
        res["by_k"][str(k)] = {"epita": {}, "c6": {}}
        # Deterministic policies
        for pol in ["earliest", "entropy", "coverage", "FW_DRU"]:
            sup_parts = [g.iloc[det_sel[pol][o][:min(k, len(g))]] for o, g in H_groups.items()]
            sup_df = pd.concat(sup_parts, axis=0)
            Z_q = pd.DataFrame(build_epita_features_for_support(sup_df, E_new_df, E_new_base, nbr_new, prior, k))
            pred_epita = m_stack.predict(Z_q, num_iteration=m_stack.best_iteration).argmax(axis=1)
            pred_c6 = c6_support_match(sup_df, E_new_df, prior)
            res["by_k"][str(k)]["epita"][pol] = eval_metrics(yE, pred_epita, oE)
            res["by_k"][str(k)]["c6"][pol] = eval_metrics(yE, pred_c6, oE)

        # Stochastic policies: random and stratified_random (average over RAND_DRAWS draws)
        for pol in ["random", "stratified_random"]:
            m_ep_list, m_c6_list = [], []
            for r_draw in range(RAND_DRAWS):
                sup_parts = []
                for o, g in H_groups.items():
                    rng = np.random.default_rng([args.seed, 700 if args.partition == "A" else 800, o, r_draw, k])
                    kk = min(k, len(g))
                    if pol == "random":
                        idx_sel = rng.permutation(len(g))[:kk]
                    else:
                        idx_sel = select_stratified_random(g["title"].values, kk, rng)
                    sup_parts.append(g.iloc[idx_sel])
                sup_df = pd.concat(sup_parts, axis=0)
                Z_q = pd.DataFrame(build_epita_features_for_support(sup_df, E_new_df, E_new_base, nbr_new, prior, k))
                pred_epita = m_stack.predict(Z_q, num_iteration=m_stack.best_iteration).argmax(axis=1)
                pred_c6 = c6_support_match(sup_df, E_new_df, prior)
                m_ep_list.append(eval_metrics(yE, pred_epita, oE))
                m_c6_list.append(eval_metrics(yE, pred_c6, oE))
            res["by_k"][str(k)]["epita"][pol] = {key: float(np.mean([d[key] for d in m_ep_list])) for key in m_ep_list[0]}
            res["by_k"][str(k)]["c6"][pol] = {key: float(np.mean([d[key] for d in m_c6_list])) for key in m_c6_list[0]}

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = f"{OUT_DIR}/dev_r2_{args.partition}_s{args.seed}.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    log("Saved", out_path, "k=10 EpiTA:", {m: round(res["by_k"]["10"]["epita"][m]["macro_f1"], 2) for m in res["by_k"]["10"]["epita"]})


if __name__ == "__main__":
    main()
