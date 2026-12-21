import os
"""Two-stage, development-only replay. Run from the new project root."""
import argparse
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow


OLD = Path(os.environ.get("GUIDE_PREPARED_DIR", "data/guide_prepared"))
INDEX = OLD / "data/incidents.parquet"
SPLIT = OLD / "data/org_split.json"
EVIDENCE = Path(os.environ.get("GUIDE_TRAIN_PARQUET", "data/guide_raw/train.parquet"))
KEY = ["OrgId", "IncidentId"]
MATCH = ["title", "det", "cat"]
FEATURES = KEY + ["ts_first"] + MATCH
LABELS = ["BenignPositive", "FalsePositive", "TruePositive"]
PARTITIONS = {"A": 20261106, "B": 20261107}
RANDOM_SEEDS = list(range(10))
BUDGETS = [5, 10]
FOLDS = 5
COMBOS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
PARAMS = dict(objective="multiclass", num_class=3, learning_rate=0.1,
              num_leaves=31, min_data_in_leaf=50, max_cat_threshold=64,
              cat_l2=10, cat_smooth=10, num_threads=8, seed=714,
              deterministic=True, force_col_wise=True, verbosity=-1)
ROUNDS = 250


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(run):
    split = json.loads(SPLIT.read_text())
    dev, locked = set(split["dev"]), set(split["lock"])
    assert len(dev) == split["n_dev"] == 924
    assert len(locked) == split["n_lock"] == 313 and dev.isdisjoint(locked)
    inputs = {str(p): sha256(p) for p in (INDEX, SPLIT, EVIDENCE)}
    where = [("OrgId", "in", sorted(dev))]
    old = pd.read_parquet(INDEX, columns=FEATURES + ["grade"], filters=where)
    assert set(old.OrgId) == dev and not old.duplicated(KEY).any()
    assert len(old) == split["incidents_dev"]
    assert set(old.grade) == set(LABELS)

    columns = KEY + ["Id", "AlertId", "Timestamp", "AlertTitle", "DetectorId", "Category"]
    raw = pd.read_parquet(EVIDENCE, columns=columns, filters=where)
    assert set(raw.OrgId) == dev
    row_key = KEY + ["Timestamp", "AlertId", "Id"]
    raw = raw.sort_values(row_key + ["DetectorId", "AlertTitle", "Category"])
    row_duplicates = int(raw.duplicated(row_key).sum())
    distinct_conflicts = int(raw.drop_duplicates().duplicated(row_key).sum())
    first = raw.drop_duplicates(KEY).rename(columns={"AlertTitle": "title",
                                      "DetectorId": "det", "Category": "cat"}).copy()
    first["ts_first"] = pd.to_datetime(first.Timestamp, utc=True).dt.as_unit("s").astype("int64")
    joined = old[KEY + ["grade", "ts_first"] + MATCH].merge(
        first[FEATURES], on=KEY, how="left", validate="one_to_one",
        suffixes=("_old", ""))
    assert not joined.isna().any().any()
    assert (joined.ts_first_old == joined.ts_first).all()
    changed = {c: int((joined[c] != joined[f"{c}_old"]).sum()) for c in MATCH}

    events = joined[FEATURES + ["grade"]].sort_values(
        ["OrgId", "ts_first", "IncidentId"]).reset_index(drop=True)
    rank = events.groupby("OrgId").cumcount()
    half = events.groupby("OrgId").OrgId.transform("size") // 2
    cutoff = events.loc[rank == half - 1].set_index("OrgId").ts_first
    events["candidate"] = events.ts_first <= events.OrgId.map(cutoff)
    sizes = events.groupby(["OrgId", "candidate"]).size().unstack(fill_value=0)
    eligible = sizes.index[(sizes[True] >= max(BUDGETS)) & (sizes[False] > 0)]
    assert len(eligible) == len(dev)  # Common cohort for both budgets.
    events[FEATURES + ["candidate"]].to_parquet(run / "features.parquet")
    events[["grade"]].to_parquet(run / "labels.parquet")
    sizes.rename(columns={True: "candidate_n", False: "query_n"}).to_csv(run / "window_sizes.csv")
    write_json(run / "manifest.json", {
        "inputs_sha256": inputs, "code_sha256": sha256(Path(__file__)),
        "protocol_sha256": sha256(Path("PROTOCOL.md")),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
                     "lightgbm": lgb.__version__},
        "orgs": len(dev), "dev_events": len(events), "excluded_locked_orgs": len(locked),
        "candidate_n": int(events.candidate.sum()), "query_n": int((~events.candidate).sum()),
        "timestamp_ties_at_cutoff_orgs": int((sizes[True] > (sizes.sum(1) // 2)).sum()),
        "extra_candidates_due_to_cutoff_ties": int((sizes[True] - sizes.sum(1) // 2).sum()),
        "repeated_evidence_row_key_count": row_duplicates,
        "distinct_conflicting_projected_rows_beyond_first": distinct_conflicts,
        "features_different_from_whole_incident": changed,
        "partitions": PARTITIONS, "random_seeds": RANDOM_SEEDS, "budgets": BUDGETS,
        "lgb_params": PARAMS, "rounds": ROUNDS,
    })
    print("Prepared timestamp-limited development snapshot", flush=True)


def encode(frame, levels):
    return pd.DataFrame({c: pd.Categorical(frame[c], categories=levels[c]) for c in MATCH},
                        index=frame.index)


def reliability(history, labels):
    """Organization-balanced same-label probability for exclusive matching levels."""
    history = history[["OrgId"] + MATCH].copy()
    history["y"] = labels.loc[history.index]
    pairs, agrees = {}, {}
    for combo in COMBOS:
        keys = ["OrgId"] + [MATCH[i] for i in combo]
        groups = history.groupby(keys + ["y"], sort=False).size()
        totals = groups.groupby(level=keys, sort=False).sum()
        pairs[combo] = (totals * (totals - 1)).groupby(level="OrgId").sum()
        agrees[combo] = (groups * (groups - 1)).groupby(level="OrgId").sum()

    def exclusive(values):
        return pd.DataFrame({
            "title": values[(0,)],
            "det": values[(1,)] - values[(0, 1)],
            "cat": values[(2,)] - values[(0, 2)] - values[(1, 2)] + values[(0, 1, 2)],
        }).fillna(0)

    denominator, numerator = exclusive(pairs), exclusive(agrees)
    assert ((denominator >= numerator) & (numerator >= 0)).all().all()
    rate = numerator.div(denominator.where(denominator > 0)).mean()
    assert not rate.isna().any()
    constrained = np.minimum.accumulate(rate.to_numpy())[::-1]
    return constrained, {
        "raw_agreement": rate.to_dict(),
        "orgs_with_pairs": (denominator > 0).sum().to_dict(),
        "ordered_pair_counts": denominator.sum().to_dict(),
        "monotone_agreement_cat_det_title": constrained.tolist(),
    }


def coverage_order(candidate, utility, k):
    """Greedy marginal utility at the best matching level per unlabeled target."""
    ids = {cols: pd.factorize(pd.MultiIndex.from_frame(
        candidate[[MATCH[i] for i in cols]]), sort=False)[0] for cols in COMBOS}
    increments = np.diff(np.column_stack([np.zeros(len(candidate)), utility]), axis=1)
    assert (increments >= -1e-12).all()
    covered = np.zeros(len(candidate), dtype=int)
    selected = []
    for _ in range(k):
        active = np.ones(len(candidate), dtype=bool)
        active[selected] = False
        weights = [inc * active * (covered < level)
                   for level, inc in enumerate(increments.T, 1)]

        def mass(cols, weight):
            group = ids[cols]
            return np.bincount(group, weights=weight)[group]

        a, b, c = weights
        gain = (mass((0,), a) + mass((1,), a) + mass((2,), a)
                - mass((0, 1), a) - mass((0, 2), a) - mass((1, 2), a)
                + mass((0, 1, 2), a) + mass((0,), b) + mass((1,), b)
                - mass((0, 1), b) + mass((0,), c) - a - b - c)
        gain = np.round(gain, 10)
        gain[~active] = -np.inf
        best = int(gain.argmax())
        selected.append(best)
        level = np.select([ids[(0,)] == ids[(0,)][best],
                           ids[(1,)] == ids[(1,)][best],
                           ids[(2,)] == ids[(2,)][best]], [3, 2, 1])
        covered = np.maximum(covered, level)
    return np.array(selected)


def select(candidate, prob, partition_seed, org, stage, rates):
    # This boundary receives neither candidate labels nor query data.
    assert list(candidate.columns) == MATCH
    k = max(BUDGETS)
    if stage == "gain":
        expected = np.maximum(rates[None, :] - prob.max(1)[:, None], 0)
        return {("expected_gain", -1): coverage_order(candidate, expected, k)}
    entropy = -(prob * np.log(np.maximum(prob, 1e-15))).sum(axis=1)
    result = {
        ("earliest", -1): np.arange(k),
        ("entropy", -1): np.argsort(-entropy, kind="stable")[:k],
        ("coverage", -1): coverage_order(candidate, np.tile([1, 2, 3], (len(candidate), 1)), k),
    }
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng([partition_seed, org, seed])
        result["random", seed] = rng.permutation(len(candidate))[:k]
    return result


def match_predict(support, query, support_labels):
    """C6: title, then detector, category, and organization majority."""
    prediction = np.full(len(query), -1)
    level = np.full(len(query), 3)
    for rank, field in enumerate(MATCH):
        keys, inverse = np.unique(support[field].to_numpy(), return_inverse=True)
        votes = np.bincount(inverse * 3 + support_labels.to_numpy(), minlength=len(keys) * 3)
        values = query[field].to_numpy()
        positions = np.searchsorted(keys, values).clip(max=len(keys) - 1)
        matched = (prediction < 0) & (keys[positions] == values)
        prediction[matched] = votes.reshape(-1, 3).argmax(1)[positions[matched]]
        level[matched] = rank
    prediction[prediction < 0] = np.bincount(support_labels, minlength=3).argmax()
    return prediction, np.bincount(level, minlength=4)


def fit_or_load(stage, path, train, labels):
    if stage == "gain":
        return lgb.Booster(model_file=str(path))
    levels = {c: sorted(train[c].unique().tolist()) for c in MATCH}
    model = lgb.train(PARAMS, lgb.Dataset(encode(train, levels), label=labels.loc[train.index],
                      categorical_feature=MATCH), num_boost_round=ROUNDS)
    model.save_model(str(path))
    return model


def replay(stage, run):
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["code_sha256"] == sha256(Path(__file__))
    assert manifest["protocol_sha256"] == sha256(Path("PROTOCOL.md"))
    features = pd.read_parquet(run / "features.parquet")
    labels = pd.read_parquet(run / "labels.parquet").grade.map(dict(zip(LABELS, range(3))))
    assert labels.index.equals(features.index) and not labels.isna().any()
    orgs = np.sort(features.OrgId.unique())
    counts, selected, splits, estimates = [], [], [], {}
    for partition, seed in PARTITIONS.items():
        folds = np.array_split(np.random.default_rng(seed).permutation(orgs), FOLDS)
        for fold, held_out in enumerate(folds):
            is_held_out = features.OrgId.isin(held_out)
            train = features.loc[~is_held_out]
            assert set(train.OrgId).isdisjoint(held_out)
            splits.extend((partition, fold, int(org)) for org in held_out)
            path = run / f"selector_{partition}{fold}.txt"
            model = fit_or_load(stage, path, train, labels)
            rates = None
            if stage == "gain":
                rates, estimates[f"{partition}{fold}"] = reliability(train.loc[train.candidate], labels)
            h = features.loc[is_held_out & features.candidate]
            levels = dict(zip(MATCH, model.pandas_categorical))
            probability = pd.DataFrame(model.predict(encode(h, levels), num_threads=8), index=h.index)
            selections = {}
            for org, candidate in h.groupby("OrgId", sort=False):
                ranks = select(candidate[MATCH], probability.loc[candidate.index].to_numpy(),
                               seed, int(org), stage, rates)
                for (policy, random_seed), rank in ranks.items():
                    support = candidate.iloc[rank]
                    assert len(support) == max(BUDGETS) and support.index.is_unique
                    selected.extend((partition, fold, int(org), policy, random_seed,
                                     i, int(row.IncidentId), int(row.ts_first))
                                    for i, row in enumerate(support.itertuples(), 1))
                    selections[org, policy, random_seed] = support

            # Freeze all selections in this fold before accessing its queries or acquired labels.
            queries = {org: g for org, g in features.loc[is_held_out & ~features.candidate]
                       .groupby("OrgId", sort=False)}
            for (org, policy, random_seed), support in selections.items():
                query = queries[org]
                assert support.ts_first.max() < query.ts_first.min()
                truth = labels.loc[query.index].to_numpy()
                for k in BUDGETS:
                    budget = support.iloc[:k]
                    acquired = labels.loc[budget.index]
                    pred, levels_count = match_predict(budget, query, acquired)
                    cm = np.bincount(truth * 3 + pred, minlength=9)
                    counts.append((partition, fold, int(org), k, policy, random_seed,
                                   *cm, *levels_count))
            print(f"{stage} {partition}{fold}: {len(train):,} training events, "
                  f"{len(h):,} candidates, {sum(map(len, queries.values())):,} query events",
                  flush=True)

    cm_columns = [f"cm_{i}{j}" for i, j in itertools.product(range(3), repeat=2)]
    pd.DataFrame(counts, columns=["partition", "fold", "org", "k", "policy", "seed"]
                 + cm_columns + ["match_title", "match_det", "match_cat", "match_none"]
                 ).to_csv(run / f"{stage}_counts.csv.gz", index=False)
    pd.DataFrame(selected, columns=["partition", "fold", "org", "policy", "seed",
                                   "rank", "IncidentId", "ts_first"]
                 ).to_csv(run / f"{stage}_selection.csv.gz", index=False)
    assignment = pd.DataFrame(splits, columns=["partition", "fold", "OrgId"])
    if stage == "baseline":
        assignment.to_csv(run / "folds.csv", index=False)
        write_json(run / "models_sha256.json", {
            p.name: sha256(p) for p in sorted(run.glob("selector_*.txt"))})
    else:
        assert assignment.equals(pd.read_csv(run / "folds.csv"))
        write_json(run / "gain_reliability.json", estimates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["baseline", "gain"])
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    start = time.time()
    if args.stage == "baseline":
        args.run.mkdir(parents=False, exist_ok=False)
        prepare(args.run)
    else:
        assert (args.run / "baseline_counts.csv.gz").is_file()
        assert not (args.run / "gain_counts.csv.gz").exists()
        hashes = json.loads((args.run / "models_sha256.json").read_text())
        assert all(sha256(args.run / name) == value for name, value in hashes.items())
    replay(args.stage, args.run)
    print(f"Completed {args.stage} in {time.time() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
