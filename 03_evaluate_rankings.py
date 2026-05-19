#!/usr/bin/env python3
# 03_evaluate_rankings.py
#
# Evaluate RAW, RAW+SS, and GRASP rankings.
#
# Inputs:
#   pool_rows.parquet
#   multiturn_rows.parquet
#   ranking_outputs/
#
# Outputs:
#   eval_outputs/
#     rankings_loaded.pkl
#     rankings_loaded_metadata.csv
#     pairwise_metrics_per_debate_pair.csv
#     pairwise_metrics_summary.csv
#     pairwise_metrics_by_model_pair.csv
#     consensus_divergence_per_model_debate.csv
#     consensus_divergence_model_summary.csv
#     consensus_farthest_by_setting.csv
#     angle_level_pairwise_metrics.csv
#     angle_level_summary.csv
#     centrality_alignment_per_model_debate.csv
#     centrality_alignment_summary.csv
#     w_similarity_per_debate_pair.csv
#     w_similarity_summary.csv
#     grasp_density_convergence_summary.csv
#     summary.json

import argparse
import ast
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


# -----------------------------
# Defaults
# -----------------------------

DEFAULT_MODELS = [
    "anthropic/claude-haiku-4.5",
    "deepseek/deepseek-v3.2",
    "google/gemini-3-flash-preview",
    "meta-llama/llama-4-scout",
    "openai/gpt-5.2-chat",
    "xiaomi/mimo-v2-flash",
]

DEFAULT_METHODS = [
    "RAW",
    "RAW+SS",
    "grasp",
    "grasp_winf",
    "grasp_w1",
    "grasp_winf_dnorm",
    "grasp_w1_dnorm",
]

METHOD_DISPLAY = {
    "RAW": "RAW",
    "RAW+SS": "RAW+SS",
    "grasp": "GRASP",
    "grasp_winf": "GRASP-Winf",
    "grasp_w1": "GRASP-W1",
    "grasp_winf_dnorm": "GRASP-Winf+Dnorm",
    "grasp_w1_dnorm": "GRASP-W1+Dnorm",
}

METHOD_ORDER = {
    "RAW": 0,
    "RAW+SS": 1,
    "grasp": 2,
    "grasp_winf": 3,
    "grasp_w1": 4,
    "grasp_winf_dnorm": 5,
    "grasp_w1_dnorm": 6,
}


# -----------------------------
# Utilities
# -----------------------------

def canonical_setting(s: str) -> str:
    s = str(s)
    if s in {"multi-turn", "multiturn", "MT", "mt"}:
        return "multiturn"
    if s in {"pool", "Pool", "P"}:
        return "pool"
    return s


def safe_name(s: str) -> str:
    return (
        str(s)
        .replace("/", "__")
        .replace(":", "_")
        .replace(" ", "_")
        .replace(".", "_")
    )


def as_list(x: Any) -> List[str]:
    if isinstance(x, list):
        return [str(v) for v in x]
    if isinstance(x, tuple):
        return [str(v) for v in x]
    if isinstance(x, np.ndarray):
        return [str(v) for v in x.tolist()]
    if isinstance(x, str):
        for parser in (json.loads, ast.literal_eval):
            try:
                y = parser(x)
                if isinstance(y, list):
                    return [str(v) for v in y]
            except Exception:
                pass
    return []


def validate_permutation(ranking: List[str], expected_ids: List[str]) -> List[str]:
    expected_ids = [str(x) for x in expected_ids]
    expected_set = set(expected_ids)

    if not isinstance(ranking, list):
        ranking = []

    clean = []
    seen = set()

    for x in ranking:
        x = str(x)
        if x in expected_set and x not in seen:
            clean.append(x)
            seen.add(x)

    for x in expected_ids:
        if x not in seen:
            clean.append(x)

    return clean


def inv_count(arr: List[int]) -> int:
    def sort_count(a):
        if len(a) <= 1:
            return a, 0

        mid = len(a) // 2
        left, inv_l = sort_count(a[:mid])
        right, inv_r = sort_count(a[mid:])

        i = j = 0
        merged = []
        inv = inv_l + inv_r

        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                j += 1
                inv += len(left) - i

        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, inv

    _, inv = sort_count(arr)
    return inv


def align_rankings(r1: List[str], r2: List[str]) -> Tuple[List[str], List[str]]:
    r2_set = set(r2)
    common = [x for x in r1 if x in r2_set]
    common_set = set(common)
    r2_common = [x for x in r2 if x in common_set]
    return common, r2_common


def kendall_tau_and_swapdist(r1: List[str], r2: List[str]) -> Tuple[float, float]:
    r1, r2 = align_rankings(r1, r2)
    n = len(r1)

    if n < 2 or set(r1) != set(r2):
        return np.nan, np.nan

    pos2 = {a: i for i, a in enumerate(r2)}
    perm = [pos2[a] for a in r1]

    inv = inv_count(perm)
    total = n * (n - 1) // 2

    swap = inv / total
    tau = 1.0 - 2.0 * swap

    return float(tau), float(swap)


def spearman_rank_corr(r1: List[str], r2: List[str]) -> float:
    r1, r2 = align_rankings(r1, r2)
    n = len(r1)

    if n < 2:
        return np.nan

    pos1 = {a: i for i, a in enumerate(r1)}
    pos2 = {a: i for i, a in enumerate(r2)}
    items = [a for a in r1 if a in pos2]

    rho, _ = spearmanr([pos1[a] for a in items], [pos2[a] for a in items])
    return float(rho) if rho is not None else np.nan


def topk_overlap(r1: List[str], r2: List[str], k: int) -> float:
    kk = min(k, len(r1), len(r2))
    if kk <= 0:
        return np.nan
    return len(set(r1[:kk]) & set(r2[:kk])) / float(kk)


def restrict_ranking(ranking: List[str], keep_ids: set) -> List[str]:
    return [x for x in ranking if x in keep_ids]


# -----------------------------
# Dataset loading
# -----------------------------

def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def normalize_rows(df: pd.DataFrame, setting: Optional[str]) -> pd.DataFrame:
    df = df.copy()

    if setting is not None:
        df["setting"] = setting
    elif "setting" not in df.columns:
        raise ValueError("Need setting column or explicit setting argument.")

    df["setting"] = df["setting"].astype(str).map(canonical_setting)

    if "debate_id" not in df.columns:
        raise ValueError("Dataset must contain debate_id.")
    if "arg_id" not in df.columns:
        raise ValueError("Dataset must contain arg_id.")
    if "motion" not in df.columns:
        df["motion"] = ""

    for col in ["side", "angle", "turn", "local_index", "generator_model"]:
        if col not in df.columns:
            df[col] = ""

    df["debate_id"] = df["debate_id"].astype(str)
    df["arg_id"] = df["arg_id"].astype(str)
    df["motion"] = df["motion"].astype(str)
    df["side"] = df["side"].astype(str)
    df["angle"] = df["angle"].astype(str)

    return df


def load_metadata(args) -> pd.DataFrame:
    if args.input:
        return normalize_rows(read_table(Path(args.input)), setting=None)

    if not args.pool_path or not args.mt_path:
        raise ValueError("Provide either --input OR both --pool-path and --mt-path.")

    pool = normalize_rows(read_table(Path(args.pool_path)), setting="pool")
    mt = normalize_rows(read_table(Path(args.mt_path)), setting="multiturn")

    cols = sorted(set(pool.columns) | set(mt.columns))
    pool = pool.reindex(columns=cols)
    mt = mt.reindex(columns=cols)

    return pd.concat([pool, mt], ignore_index=True)


def build_expected_ids(df: pd.DataFrame) -> Dict[Tuple[str, str], List[str]]:
    expected = {}

    for (setting, debate_id), g in df.groupby(["setting", "debate_id"], sort=False):
        g = g.copy()

        g["_turn_sort"] = pd.to_numeric(g.get("turn", ""), errors="coerce")
        g["_local_sort"] = pd.to_numeric(g.get("local_index", ""), errors="coerce")
        g = g.sort_values(["_turn_sort", "_local_sort", "arg_id"], na_position="last")

        expected[(str(setting), str(debate_id))] = g["arg_id"].astype(str).tolist()

    return expected


def build_angle_ids(df: pd.DataFrame) -> Dict[Tuple[str, str, str], set]:
    out = {}

    for (setting, debate_id, angle), g in df.groupby(["setting", "debate_id", "angle"], sort=False):
        out[(str(setting), str(debate_id), str(angle))] = set(g["arg_id"].astype(str))

    return out


# -----------------------------
# Ranking loading
# -----------------------------

def load_grasp_rankings(
    rankings_dir: Path,
    models: List[str],
    expected_ids: Dict[Tuple[str, str], List[str]],
    variants: List[str],
) -> pd.DataFrame:
    rows = []

    for variant in variants:
        for model in models:
            p = rankings_dir / f"{variant}_rankings_{safe_name(model)}.parquet"
            if not p.exists():
                print(f"[missing {variant}] {p}")
                continue

            df = pd.read_parquet(p)

            for _, r in df.iterrows():
                setting = canonical_setting(r.get("setting", ""))
                debate_id = str(r.get("debate_id", ""))
                key = (setting, debate_id)

                if key not in expected_ids:
                    continue

                raw_ranking = as_list(r.get("ranking", []))
                ranking = validate_permutation(raw_ranking, expected_ids[key])

                raw_match = sum(x in set(expected_ids[key]) for x in raw_ranking)
                raw_match_frac = raw_match / max(1, len(raw_ranking))

                rows.append(
                    {
                        "method": variant,
                        "method_display": METHOD_DISPLAY.get(variant, variant),
                        "model": model,
                        "setting": setting,
                        "debate_id": debate_id,
                        "motion": r.get("motion", ""),
                        "n_args": len(ranking),
                        "ranking": ranking,
                        "raw_match_frac": raw_match_frac,
                        "iters": r.get("iters", np.nan),
                        "converged": r.get("converged", np.nan),
                        "path": str(p),
                    }
                )

    return pd.DataFrame(rows)


def load_json_rankings(
    rankings_dir: Path,
    method_dir: str,
    method_name: str,
    method_key: str,
    models: List[str],
    expected_ids: Dict[Tuple[str, str], List[str]],
) -> pd.DataFrame:
    root = rankings_dir / method_dir
    rows = []

    if not root.exists():
        print(f"[missing {method_name}] {root}")
        return pd.DataFrame()

    files = sorted(root.rglob("*.json"))
    files = [
        p for p in files
        if not p.name.endswith(".error.json") and p.name != "summary.json"
    ]

    for p in files:
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue

        if "ranking" not in rec:
            continue

        model = str(rec.get("model", ""))
        if model not in models:
            continue

        setting = canonical_setting(rec.get("setting", ""))
        debate_id = str(rec.get("debate_id", ""))
        key = (setting, debate_id)

        if key not in expected_ids:
            continue

        raw_ranking = as_list(rec.get("ranking", []))
        ranking = validate_permutation(raw_ranking, expected_ids[key])

        expected_set = set(expected_ids[key])
        raw_match = sum(str(x) in expected_set for x in raw_ranking)
        raw_match_frac = raw_match / max(1, len(raw_ranking))

        rows.append(
            {
                "method": method_key,
                "method_display": method_name,
                "model": model,
                "setting": setting,
                "debate_id": debate_id,
                "motion": rec.get("motion", ""),
                "n_args": len(ranking),
                "ranking": ranking,
                "raw_match_frac": raw_match_frac,
                "iters": np.nan,
                "converged": np.nan,
                "path": str(p),
            }
        )

    return pd.DataFrame(rows)


def load_all_rankings(
    rankings_dir: Path,
    models: List[str],
    expected_ids: Dict[Tuple[str, str], List[str]],
    methods: List[str],
) -> pd.DataFrame:
    frames = []

    grasp_variants = [m for m in methods if m in GRASP_VARIANTS_AVAILABLE()]
    if grasp_variants:
        frames.append(load_grasp_rankings(rankings_dir, models, expected_ids, grasp_variants))

    if "RAW" in methods:
        frames.append(load_json_rankings(rankings_dir, "raw", "RAW", "RAW", models, expected_ids))

    if "RAW+SS" in methods:
        frames.append(load_json_rankings(rankings_dir, "raw_ss", "RAW+SS", "RAW+SS", models, expected_ids))

    frames = [f for f in frames if f is not None and not f.empty]

    if not frames:
        raise RuntimeError(f"No rankings found under {rankings_dir}")

    out = pd.concat(frames, ignore_index=True)
    out["setting"] = out["setting"].map(canonical_setting)
    return out


def GRASP_VARIANTS_AVAILABLE() -> List[str]:
    return [
        "grasp",
        "grasp_winf",
        "grasp_w1",
        "grasp_winf_dnorm",
        "grasp_w1_dnorm",
    ]


# -----------------------------
# Pairwise agreement
# -----------------------------

def make_debate_ranking_dict(
    rank_df: pd.DataFrame,
    min_models: int = 2,
) -> Dict[Tuple[str, str, str], Dict[str, List[str]]]:
    out = {}

    for (method, setting, debate_id), g in rank_df.groupby(["method", "setting", "debate_id"], sort=False):
        m2r = {}
        for _, row in g.iterrows():
            model = str(row["model"])
            if model not in m2r:
                m2r[model] = row["ranking"]

        if len(m2r) >= min_models:
            out[(str(method), str(setting), str(debate_id))] = m2r

    return out


def pairwise_metrics(deb2r: Dict[Tuple[str, str, str], Dict[str, List[str]]]) -> pd.DataFrame:
    rows = []

    for (method, setting, debate_id), m2r in deb2r.items():
        present = sorted(m2r.keys())
        if len(present) < 2:
            continue

        for m1, m2 in combinations(present, 2):
            r1 = m2r[m1]
            r2 = m2r[m2]

            tau, swap = kendall_tau_and_swapdist(r1, r2)
            rho = spearman_rank_corr(r1, r2)

            rows.append(
                {
                    "method": method,
                    "method_display": METHOD_DISPLAY.get(method, method),
                    "setting": setting,
                    "debate_id": debate_id,
                    "m1": m1,
                    "m2": m2,
                    "tau": tau,
                    "swap": swap,
                    "rho": rho,
                    "top3": topk_overlap(r1, r2, 3),
                    "top5": topk_overlap(r1, r2, 5),
                    "n_args": min(len(r1), len(r2)),
                    "n_models_in_debate": len(present),
                }
            )

    return pd.DataFrame(rows)


def summarize_pairwise(pair_df: pd.DataFrame) -> pd.DataFrame:
    if pair_df.empty:
        return pd.DataFrame()

    rows = []

    for (method, setting), g in pair_df.groupby(["method", "setting"], sort=False):
        row = {
            "method": method,
            "method_display": METHOD_DISPLAY.get(method, method),
            "setting": setting,
            "n_pairs": len(g),
            "n_debates": g["debate_id"].nunique(),
            "tau": float(g["tau"].mean()),
            "swap": float(g["swap"].mean()),
            "rho": float(g["rho"].mean()),
            "top3": float(g["top3"].mean()),
            "top5": float(g["top5"].mean()),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df["_order"] = df["method"].map(METHOD_ORDER).fillna(99)
    return df.sort_values(["_order", "setting"]).drop(columns="_order")


def summarize_pairwise_by_model_pair(pair_df: pd.DataFrame) -> pd.DataFrame:
    if pair_df.empty:
        return pd.DataFrame()

    return (
        pair_df.groupby(["method", "method_display", "setting", "m1", "m2"], sort=False)
        .agg(
            tau=("tau", "mean"),
            swap=("swap", "mean"),
            rho=("rho", "mean"),
            top3=("top3", "mean"),
            top5=("top5", "mean"),
            n_debates=("debate_id", "nunique"),
            n_pairs=("tau", "size"),
        )
        .reset_index()
    )


# -----------------------------
# Consensus divergence
# -----------------------------

def borda_consensus(rankings: List[List[str]]) -> List[str]:
    rankings = [r for r in rankings if isinstance(r, list) and len(r) > 0]
    if not rankings:
        return []

    items = list(rankings[0])
    item_set = set(items)
    n = len(items)

    scores = defaultdict(float)
    for r in rankings:
        if set(r) != item_set:
            continue
        for pos, item in enumerate(r):
            scores[item] += n - pos - 1

    return sorted(items, key=lambda x: (-scores[x], x))


def pairwise_preference_counts(rankings: List[List[str]]) -> Dict[Tuple[str, str], int]:
    items = list(rankings[0])
    counts = defaultdict(int)

    for r in rankings:
        pos = {a: i for i, a in enumerate(r)}
        for a, b in combinations(items, 2):
            if pos[a] < pos[b]:
                counts[(a, b)] += 1
            else:
                counts[(b, a)] += 1

    return counts


def greedy_kemeny_consensus(rankings: List[List[str]]) -> List[str]:
    rankings = [r for r in rankings if isinstance(r, list) and len(r) > 0]
    if not rankings:
        return []

    items = list(rankings[0])
    item_set = set(items)
    clean = [r for r in rankings if set(r) == item_set]
    if not clean:
        clean = rankings

    counts = pairwise_preference_counts(clean)
    majority_wins = defaultdict(int)
    majority_margin = defaultdict(int)

    for a, b in combinations(items, 2):
        cab = counts[(a, b)]
        cba = counts[(b, a)]

        if cab >= cba:
            majority_wins[a] += 1
            majority_margin[a] += cab - cba
            majority_margin[b] -= cab - cba
        else:
            majority_wins[b] += 1
            majority_margin[b] += cba - cab
            majority_margin[a] -= cba - cab

    borda = borda_consensus(clean)
    borda_pos = {a: i for i, a in enumerate(borda)}

    return sorted(
        items,
        key=lambda x: (
            -majority_wins[x],
            -majority_margin[x],
            borda_pos.get(x, 10**9),
            x,
        ),
    )


def consensus_divergence(
    deb2r: Dict[Tuple[str, str, str], Dict[str, List[str]]],
    min_models: int,
) -> pd.DataFrame:
    rows = []

    for (method, setting, debate_id), m2r in deb2r.items():
        present = sorted(m2r.keys())
        if len(present) < min_models:
            continue

        rankings = [m2r[m] for m in present]
        borda = borda_consensus(rankings)
        kemeny = greedy_kemeny_consensus(rankings)

        if not borda or not kemeny:
            continue

        for m in present:
            r = m2r[m]
            tau_b, swap_b = kendall_tau_and_swapdist(r, borda)
            tau_k, swap_k = kendall_tau_and_swapdist(r, kemeny)

            rows.append(
                {
                    "method": method,
                    "method_display": METHOD_DISPLAY.get(method, method),
                    "setting": setting,
                    "debate_id": debate_id,
                    "model": m,
                    "borda_tau": tau_b,
                    "borda_swap": swap_b,
                    "kemeny_tau": tau_k,
                    "kemeny_swap": swap_k,
                    "n_args": len(r),
                    "n_models_in_consensus": len(present),
                    "borda_consensus": borda,
                    "kemeny_consensus": kemeny,
                }
            )

    return pd.DataFrame(rows)


def summarize_consensus(cons_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if cons_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    model_summary = (
        cons_df.groupby(["method", "method_display", "setting", "model"], sort=False)
        .agg(
            borda_swap=("borda_swap", "mean"),
            kemeny_swap=("kemeny_swap", "mean"),
            borda_tau=("borda_tau", "mean"),
            kemeny_tau=("kemeny_tau", "mean"),
            n_debates=("debate_id", "nunique"),
        )
        .reset_index()
    )

    farthest_rows = []
    for (method, setting), g in model_summary.groupby(["method", "setting"], sort=False):
        rb = g.loc[g["borda_swap"].idxmax()]
        rk = g.loc[g["kemeny_swap"].idxmax()]

        farthest_rows.append(
            {
                "method": method,
                "method_display": METHOD_DISPLAY.get(method, method),
                "setting": setting,
                "borda_outlier": rb["model"],
                "borda_swap": float(rb["borda_swap"]),
                "kemeny_outlier": rk["model"],
                "kemeny_swap": float(rk["kemeny_swap"]),
            }
        )

    farthest = pd.DataFrame(farthest_rows)
    farthest["_order"] = farthest["method"].map(METHOD_ORDER).fillna(99)
    farthest = farthest.sort_values(["_order", "setting"]).drop(columns="_order")

    return model_summary, farthest


# -----------------------------
# Angle-level agreement
# -----------------------------

def angle_level_agreement(
    deb2r: Dict[Tuple[str, str, str], Dict[str, List[str]]],
    angle_ids: Dict[Tuple[str, str, str], set],
) -> pd.DataFrame:
    rows = []
    all_angles = sorted({k[2] for k in angle_ids.keys()})

    for (method, setting, debate_id), m2r in deb2r.items():
        present = sorted(m2r.keys())
        if len(present) < 2:
            continue

        for angle in all_angles:
            keep = angle_ids.get((setting, debate_id, angle), set())
            if len(keep) < 2:
                continue

            for m1, m2 in combinations(present, 2):
                r1 = restrict_ranking(m2r[m1], keep)
                r2 = restrict_ranking(m2r[m2], keep)

                if len(r1) < 2 or len(r2) < 2:
                    continue

                tau, swap = kendall_tau_and_swapdist(r1, r2)
                rho = spearman_rank_corr(r1, r2)

                rows.append(
                    {
                        "method": method,
                        "method_display": METHOD_DISPLAY.get(method, method),
                        "setting": setting,
                        "debate_id": debate_id,
                        "angle": angle,
                        "m1": m1,
                        "m2": m2,
                        "tau": tau,
                        "swap": swap,
                        "rho": rho,
                        "top3": topk_overlap(r1, r2, 3),
                        "top5": topk_overlap(r1, r2, 5),
                        "n_angle_args": len(r1),
                    }
                )

    return pd.DataFrame(rows)


def summarize_angle(angle_df: pd.DataFrame) -> pd.DataFrame:
    if angle_df.empty:
        return pd.DataFrame()

    return (
        angle_df.groupby(["method", "method_display", "setting", "angle"], sort=False)
        .agg(
            top3=("top3", "mean"),
            top5=("top5", "mean"),
            swap=("swap", "mean"),
            rho=("rho", "mean"),
            tau=("tau", "mean"),
            n_pairs=("tau", "size"),
            n_debates=("debate_id", "nunique"),
        )
        .reset_index()
    )


# -----------------------------
# NLI / W utilities
# -----------------------------

def find_nli_file(nli_dir: Path, model: str) -> Optional[Path]:
    safe = safe_name(model)
    candidates = [
        nli_dir / f"nli_pairs_{safe}.parquet",
        nli_dir / f"{safe}.parquet",
    ]

    for p in candidates:
        if p.exists():
            return p

    hits = list(nli_dir.glob(f"*{safe}*.parquet"))
    if hits:
        return hits[0]

    return None


def load_nli_scores(nli_dir: Path, models: List[str]) -> Dict[str, pd.DataFrame]:
    out = {}

    for m in models:
        p = find_nli_file(nli_dir, m)

        if p is None:
            print(f"[NLI] missing file for {m}")
            continue

        d = pd.read_parquet(p).copy()

        if "attack_score" not in d.columns:
            raise ValueError(f"{p} missing attack_score column.")

        need = {"setting", "debate_id", "a_id", "b_id", "attack_score"}
        missing = need - set(d.columns)
        if missing:
            raise ValueError(f"{p} missing columns: {missing}")

        d["setting"] = d["setting"].astype(str).map(canonical_setting)
        d["debate_id"] = d["debate_id"].astype(str)
        d["a_id"] = d["a_id"].astype(str)
        d["b_id"] = d["b_id"].astype(str)
        d["attack_score"] = pd.to_numeric(d["attack_score"], errors="coerce").fillna(0.0)

        out[m] = d[["setting", "debate_id", "a_id", "b_id", "attack_score"]]

    return out


def build_W_from_scores(score_df: pd.DataFrame, arg_ids: List[str]) -> np.ndarray:
    idx = {a: i for i, a in enumerate(arg_ids)}
    n = len(arg_ids)
    W = np.zeros((n, n), dtype=np.float64)

    for r in score_df.itertuples(index=False):
        i = idx.get(str(r.a_id))
        j = idx.get(str(r.b_id))
        if i is None or j is None or i == j:
            continue
        W[i, j] = float(r.attack_score)

    return W


# -----------------------------
# Centrality alignment
# -----------------------------

def centrality_alignment(
    rank_df: pd.DataFrame,
    nli_scores: Dict[str, pd.DataFrame],
    expected_ids: Dict[Tuple[str, str], List[str]],
) -> pd.DataFrame:
    rows = []

    grouped_scores = {}
    for m, d in nli_scores.items():
        grouped_scores[m] = {
            (str(setting), str(debate_id)): g
            for (setting, debate_id), g in d.groupby(["setting", "debate_id"], sort=False)
        }

    for _, row in rank_df.iterrows():
        method = str(row["method"])
        model = str(row["model"])
        if model not in grouped_scores:
            continue

        setting = canonical_setting(row["setting"])
        debate_id = str(row["debate_id"])
        key = (setting, debate_id)

        if key not in grouped_scores[model] or key not in expected_ids:
            continue

        ranking = row["ranking"]
        ids = expected_ids[key]
        id_set = set(ids)

        g = grouped_scores[model][key]

        instr = (
            g[g["b_id"].isin(id_set)]
            .groupby("b_id")["attack_score"]
            .sum()
            .to_dict()
        )

        positions = {a: i for i, a in enumerate(ranking)}
        items = [a for a in ids if a in positions]

        if len(items) < 2:
            continue

        rank_strength = np.array([-positions[a] for a in items], dtype=float)
        in_strength = np.array([instr.get(a, 0.0) for a in items], dtype=float)

        if np.all(in_strength == in_strength[0]):
            rho = np.nan
        else:
            rho, _ = spearmanr(rank_strength, in_strength)

        rows.append(
            {
                "method": method,
                "method_display": METHOD_DISPLAY.get(method, method),
                "setting": setting,
                "debate_id": debate_id,
                "model": model,
                "rho_rank_vs_instrength": float(rho) if rho is not None else np.nan,
                "mean_in_strength": float(np.mean(in_strength)),
                "max_in_strength": float(np.max(in_strength)),
                "n_args": len(items),
            }
        )

    return pd.DataFrame(rows)


def summarize_centrality(cent_df: pd.DataFrame) -> pd.DataFrame:
    if cent_df.empty:
        return pd.DataFrame()

    return (
        cent_df.groupby(["method", "method_display", "setting"], sort=False)
        .agg(
            mean_rho=("rho_rank_vs_instrength", "mean"),
            median_rho=("rho_rank_vs_instrength", "median"),
            n=("rho_rank_vs_instrength", "size"),
        )
        .reset_index()
    )


# -----------------------------
# W similarity and density/convergence
# -----------------------------

def w_similarity(
    nli_scores: Dict[str, pd.DataFrame],
    expected_ids: Dict[Tuple[str, str], List[str]],
) -> pd.DataFrame:
    rows = []

    grouped = {}
    for m, d in nli_scores.items():
        grouped[m] = {
            (str(s), str(did)): g
            for (s, did), g in d.groupby(["setting", "debate_id"], sort=False)
        }

    models = sorted(grouped.keys())

    for key, arg_ids in expected_ids.items():
        setting, debate_id = key

        Ws = {}
        for m in models:
            if key not in grouped[m]:
                continue
            Ws[m] = build_W_from_scores(grouped[m][key], arg_ids)

        for m1, m2 in combinations(sorted(Ws.keys()), 2):
            W1 = Ws[m1]
            W2 = Ws[m2]
            mask = ~np.eye(W1.shape[0], dtype=bool)
            x = W1[mask].reshape(-1)
            y = W2[mask].reshape(-1)

            if np.std(x) == 0 or np.std(y) == 0:
                corr = np.nan
            else:
                corr, _ = pearsonr(x, y)

            rows.append(
                {
                    "setting": setting,
                    "debate_id": debate_id,
                    "m1": m1,
                    "m2": m2,
                    "pearson_W": float(corr) if corr is not None else np.nan,
                    "mean_W_m1": float(np.mean(x)),
                    "mean_W_m2": float(np.mean(y)),
                    "density_pos_m1": float(np.mean(x > 0)),
                    "density_pos_m2": float(np.mean(y > 0)),
                    "n_args": len(arg_ids),
                }
            )

    return pd.DataFrame(rows)


def summarize_w_similarity(w_df: pd.DataFrame) -> pd.DataFrame:
    if w_df.empty:
        return pd.DataFrame()

    return (
        w_df.groupby("setting", sort=False)
        .agg(
            pearson_W=("pearson_W", "mean"),
            pearson_W_median=("pearson_W", "median"),
            n_pairs=("pearson_W", "size"),
            n_debates=("debate_id", "nunique"),
        )
        .reset_index()
    )


def grasp_density_convergence_summary(
    rank_df: pd.DataFrame,
    nli_scores: Dict[str, pd.DataFrame],
    expected_ids: Dict[Tuple[str, str], List[str]],
) -> pd.DataFrame:
    rows = []

    grouped = {}
    for m, d in nli_scores.items():
        grouped[m] = {
            (str(s), str(did)): g
            for (s, did), g in d.groupby(["setting", "debate_id"], sort=False)
        }

    grasp_df = rank_df[rank_df["method"].isin(GRASP_VARIANTS_AVAILABLE())].copy()

    for _, r in grasp_df.iterrows():
        method = str(r["method"])
        model = str(r["model"])
        setting = canonical_setting(r["setting"])
        debate_id = str(r["debate_id"])
        key = (setting, debate_id)

        if model not in grouped or key not in grouped[model] or key not in expected_ids:
            continue

        W = build_W_from_scores(grouped[model][key], expected_ids[key])
        mask = ~np.eye(W.shape[0], dtype=bool)
        off = W[mask]

        rows.append(
            {
                "method": method,
                "method_display": METHOD_DISPLAY.get(method, method),
                "setting": setting,
                "debate_id": debate_id,
                "model": model,
                "density_pos": float(np.mean(off > 0)),
                "mean_offdiag": float(np.mean(off)),
                "mean_positive_offdiag": float(np.mean(off[off > 0])) if np.any(off > 0) else np.nan,
                "iters": r.get("iters", np.nan),
                "converged": r.get("converged", np.nan),
                "n_args": W.shape[0],
            }
        )

    return pd.DataFrame(rows)


# -----------------------------
# Printing helpers
# -----------------------------

def print_main_table(pair_summary: pd.DataFrame) -> None:
    if pair_summary.empty:
        return

    print("\n=== Main setting-wise agreement table ===")
    print(pair_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== LaTeX rows: agreement table ===")
    for method, g in pair_summary.groupby("method", sort=False):
        pool = g[g["setting"] == "pool"]
        mt = g[g["setting"] == "multiturn"]

        if pool.empty or mt.empty:
            continue

        p = pool.iloc[0]
        m = mt.iloc[0]

        disp = METHOD_DISPLAY.get(method, method)
        print(
            f"{disp} "
            f"& {p['tau']:.3f} & {m['tau']:.3f} "
            f"& {p['swap']:.3f} & {m['swap']:.3f} "
            f"& {p['rho']:.3f} & {m['rho']:.3f} "
            f"& {p['top3']:.3f} & {m['top3']:.3f} "
            f"& {p['top5']:.3f} & {m['top5']:.3f} \\\\"
        )


def print_consensus_table(cons_farthest: pd.DataFrame) -> None:
    if cons_farthest.empty:
        return

    print("\n=== Consensus farthest-by-setting table ===")
    print(cons_farthest.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== LaTeX rows: consensus table ===")
    for method, g in cons_farthest.groupby("method", sort=False):
        pool = g[g["setting"] == "pool"]
        mt = g[g["setting"] == "multiturn"]

        if pool.empty or mt.empty:
            continue

        p = pool.iloc[0]
        m = mt.iloc[0]
        disp = METHOD_DISPLAY.get(method, method)

        print(
            f"{disp} "
            f"& {p['borda_swap']:.1f} & {m['borda_swap']:.1f} "
            f"& {p['kemeny_swap']:.1f} & {m['kemeny_swap']:.1f} "
            f"& {p['borda_outlier']} \\\\"
        )


# -----------------------------
# Main
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate RAW, RAW+SS, and GRASP rankings.")

    p.add_argument("--rankings-dir", required=True, type=str)
    p.add_argument("--out-dir", default="eval_outputs", type=str)

    p.add_argument("--input", default=None, type=str)
    p.add_argument("--pool-path", default=None, type=str)
    p.add_argument("--mt-path", default=None, type=str)

    p.add_argument("--models", default=None, type=str)
    p.add_argument("--methods", default=None, type=str)

    p.add_argument("--min-consensus-models", type=int, default=3)

    return p.parse_args()


def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rankings_dir = Path(args.rankings_dir)

    models = DEFAULT_MODELS
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]

    methods = DEFAULT_METHODS
    if args.methods:
        raw_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        methods = []
        for m in raw_methods:
            if m.lower() == "raw":
                methods.append("RAW")
            elif m.lower() in {"raw_ss", "raw+ss"}:
                methods.append("RAW+SS")
            else:
                methods.append(m)

    print("Loading metadata...")
    meta_df = load_metadata(args)
    expected_ids = build_expected_ids(meta_df)
    angle_ids = build_angle_ids(meta_df)

    print("Loading rankings...")
    rank_df = load_all_rankings(
        rankings_dir=rankings_dir,
        models=models,
        expected_ids=expected_ids,
        methods=methods,
    )

    print("Ranking rows:", len(rank_df))
    print("Unique debates:", rank_df[["setting", "debate_id"]].drop_duplicates().shape[0])
    print("Methods found:", sorted(rank_df["method"].unique()))
    print("Models found:", sorted(rank_df["model"].unique()))

    print("\nID match sanity:")
    print(rank_df["raw_match_frac"].describe())
    if rank_df["raw_match_frac"].mean() < 0.9:
        print("WARNING: mean raw_match_frac < 0.9. Ranking IDs may not match metadata IDs.")

    rank_df.to_pickle(out_dir / "rankings_loaded.pkl")
    rank_df.drop(columns=["ranking"]).to_csv(out_dir / "rankings_loaded_metadata.csv", index=False)

    print("\nComputing pairwise agreement...")
    deb2r_pair = make_debate_ranking_dict(rank_df, min_models=2)
    pair_df = pairwise_metrics(deb2r_pair)
    pair_summary = summarize_pairwise(pair_df)
    pair_model_summary = summarize_pairwise_by_model_pair(pair_df)

    pair_df.to_csv(out_dir / "pairwise_metrics_per_debate_pair.csv", index=False)
    pair_summary.to_csv(out_dir / "pairwise_metrics_summary.csv", index=False)
    pair_model_summary.to_csv(out_dir / "pairwise_metrics_by_model_pair.csv", index=False)

    print("\nComputing consensus divergence...")
    deb2r_cons = make_debate_ranking_dict(rank_df, min_models=args.min_consensus_models)
    cons_df = consensus_divergence(deb2r_cons, min_models=args.min_consensus_models)
    cons_model_summary, cons_farthest = summarize_consensus(cons_df)

    if not cons_df.empty:
        cons_csv = cons_df.copy()
        cons_csv["borda_consensus"] = cons_csv["borda_consensus"].map(lambda x: json.dumps(x, ensure_ascii=False))
        cons_csv["kemeny_consensus"] = cons_csv["kemeny_consensus"].map(lambda x: json.dumps(x, ensure_ascii=False))

        cons_csv.to_csv(out_dir / "consensus_divergence_per_model_debate.csv", index=False)
        cons_model_summary.to_csv(out_dir / "consensus_divergence_model_summary.csv", index=False)
        cons_farthest.to_csv(out_dir / "consensus_farthest_by_setting.csv", index=False)

    print("\nComputing angle-level agreement...")
    angle_df = angle_level_agreement(deb2r_pair, angle_ids)
    angle_summary = summarize_angle(angle_df)

    angle_df.to_csv(out_dir / "angle_level_pairwise_metrics.csv", index=False)
    angle_summary.to_csv(out_dir / "angle_level_summary.csv", index=False)

    print("\nLoading NLI/W scores...")
    nli_scores = load_nli_scores(rankings_dir, models)

    print("Computing centrality alignment...")
    cent_df = centrality_alignment(rank_df, nli_scores, expected_ids)
    cent_summary = summarize_centrality(cent_df)

    cent_df.to_csv(out_dir / "centrality_alignment_per_model_debate.csv", index=False)
    cent_summary.to_csv(out_dir / "centrality_alignment_summary.csv", index=False)

    print("Computing W similarity...")
    w_df = w_similarity(nli_scores, expected_ids)
    w_summary = summarize_w_similarity(w_df)

    w_df.to_csv(out_dir / "w_similarity_per_debate_pair.csv", index=False)
    w_summary.to_csv(out_dir / "w_similarity_summary.csv", index=False)

    print("Computing density/convergence summary...")
    dens_df = grasp_density_convergence_summary(rank_df, nli_scores, expected_ids)
    dens_summary = (
        dens_df.groupby(["method", "method_display", "setting", "model"], sort=False)
        .agg(
            density_pos=("density_pos", "mean"),
            mean_offdiag=("mean_offdiag", "mean"),
            mean_positive_offdiag=("mean_positive_offdiag", "mean"),
            iters=("iters", "mean"),
            n_debates=("debate_id", "nunique"),
        )
        .reset_index()
        if not dens_df.empty else pd.DataFrame()
    )

    dens_df.to_csv(out_dir / "grasp_density_convergence_per_debate.csv", index=False)
    dens_summary.to_csv(out_dir / "grasp_density_convergence_summary.csv", index=False)

    summary = {
        "rankings_dir": str(rankings_dir),
        "out_dir": str(out_dir),
        "models": models,
        "methods": methods,
        "n_rankings": int(len(rank_df)),
        "n_debates": int(rank_df[["setting", "debate_id"]].drop_duplicates().shape[0]),
        "mean_raw_match_frac": float(rank_df["raw_match_frac"].mean()),
        "pairwise_summary": pair_summary.to_dict(orient="records"),
        "consensus_farthest_by_setting": cons_farthest.to_dict(orient="records") if not cons_farthest.empty else [],
        "w_similarity_summary": w_summary.to_dict(orient="records") if not w_summary.empty else [],
        "centrality_alignment_summary": cent_summary.to_dict(orient="records") if not cent_summary.empty else [],
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print_main_table(pair_summary)
    print_consensus_table(cons_farthest)

    if not w_summary.empty:
        print("\n=== W similarity summary ===")
        print(w_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if not cent_summary.empty:
        print("\n=== Centrality summary ===")
        print(cent_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if not angle_summary.empty:
        print("\n=== Angle-level summary ===")
        print(angle_summary.head(30).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\nSaved outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()