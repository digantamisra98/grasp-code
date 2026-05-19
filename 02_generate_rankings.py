#!/usr/bin/env python3
# 02_generate_rankings.py
#
# Generate RAW, RAW+SS, and GRASP rankings for STRUCTDEBATE.
#
# Inputs:
#   pool_rows.parquet
#   multiturn_rows.parquet
#
# Outputs:
#   nli_pairs_<judge>.parquet
#   grasp_rankings_<judge>.parquet
#   grasp_winf_rankings_<judge>.parquet
#   grasp_w1_rankings_<judge>.parquet
#   grasp_winf_dnorm_rankings_<judge>.parquet
#   grasp_w1_dnorm_rankings_<judge>.parquet
#   raw/<setting>/<debate_id>/<judge>.json
#   raw_ss/<setting>/<debate_id>/<judge>.json
#
# Usage:
#   export OPENROUTER_API_KEY="..."
#   python code/02_generate_rankings.py \
#     --pool-path structdebate_final/pool_rows.parquet \
#     --mt-path structdebate_final/multiturn_rows.parquet \
#     --out-dir ranking_outputs \
#     --methods grasp,raw,raw_ss \
#     --nli-concurrency 40 \
#     --rank-concurrency 10

import argparse
import asyncio
import ast
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import numpy as np
import pandas as pd
from tqdm.asyncio import tqdm_asyncio


# -----------------------------
# Configuration
# -----------------------------

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_JUDGE_MODELS = [
    "anthropic/claude-haiku-4.5",
    "deepseek/deepseek-v3.2",
    "google/gemini-3-flash-preview",
    "meta-llama/llama-4-scout",
    "openai/gpt-5.2-chat",
    "xiaomi/mimo-v2-flash",
]

GRASP_VARIANTS = [
    "grasp",
    "grasp_winf",
    "grasp_w1",
    "grasp_winf_dnorm",
    "grasp_w1_dnorm",
]


# -----------------------------
# Prompts
# -----------------------------

NLI_SYSTEM = (
    "You are an interaction scorer for debate arguments.\n"
    "Given Argument A and Argument B, output how strongly Argument A attacks "
    "or undermines Argument B.\n\n"
    "Return ONLY valid JSON with keys:\n"
    "{\"attack_score\": number}\n\n"
    "Rules:\n"
    "- attack_score must be a real-valued number in [0,1].\n"
    "- 0.0 means: Argument A does not undermine Argument B at all "
    "(supportive or unrelated).\n"
    "- 1.0 means: Argument A directly contradicts or strongly refutes Argument B.\n"
    "- Use the full continuous range; do NOT restrict to discrete steps.\n"
    "- You must always output a score (never null).\n"
    "- Output JSON only. No extra text."
)

RAW_SYSTEM = (
    "You are a careful debate judge. "
    "Rank arguments by how strong and sufficient they are. "
    "Return ONLY valid JSON."
)

RAW_SS_SYSTEM = (
    "You are a careful structural argument judge. "
    "Rank arguments by structural sufficiency, not by persuasion, truth, rhetoric, style, factuality, "
    "or your own agreement with the motion. "
    "Return ONLY valid JSON."
)

STRUCTURAL_SUFFICIENCY_TEXT = """
Structural sufficiency is a graph-relative notion of argument robustness.

An argument is structurally strong when it withstands the explicit attacks present in the debate.
An argument should be ranked higher if its attackers are themselves countered, weakened, or answered by other arguments.

Do not rank by:
- truth,
- factual correctness,
- persuasiveness,
- rhetorical polish,
- writing style,
- verbosity,
- your own agreement with the claim.

Focus only on how well the argument is positioned in the explicit attack-defense structure of the debate.
"""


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


def clean_text(s: str) -> str:
    s = str(s).replace("\xa0", " ")
    return " ".join(s.split()).strip()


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


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        obj = json.loads(text[start:end + 1])
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Could not parse JSON object from response: {text[:500]}")


def validate_ranking(ranking: Any, expected_ids: List[str]) -> List[str]:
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


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# -----------------------------
# Data loading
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
        raise ValueError("Missing setting column and no setting argument provided.")

    df["setting"] = df["setting"].astype(str).map(canonical_setting)

    if "debate_id" not in df.columns:
        raise ValueError("Dataset must contain debate_id.")
    if "arg_id" not in df.columns:
        raise ValueError("Dataset must contain arg_id.")
    if "motion" not in df.columns:
        df["motion"] = ""
    if "text_trunc" not in df.columns:
        if "text" not in df.columns:
            raise ValueError("Dataset must contain text or text_trunc.")
        df["text_trunc"] = df["text"].astype(str)
    if "text" not in df.columns:
        df["text"] = df["text_trunc"].astype(str)

    for col in ["side", "angle", "turn", "generator_model", "local_index"]:
        if col not in df.columns:
            df[col] = ""

    df["debate_id"] = df["debate_id"].astype(str)
    df["arg_id"] = df["arg_id"].astype(str)
    df["motion"] = df["motion"].astype(str)
    df["text"] = df["text"].astype(str)
    df["text_trunc"] = df["text_trunc"].astype(str)
    df["side"] = df["side"].astype(str)
    df["angle"] = df["angle"].astype(str)

    return df


def load_metadata(args: argparse.Namespace) -> pd.DataFrame:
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


def build_debates(df: pd.DataFrame, use_full_text: bool = False) -> List[Dict[str, Any]]:
    text_col = "text" if use_full_text else "text_trunc"

    debates = []
    for (setting, debate_id), g in df.groupby(["setting", "debate_id"], sort=False):
        g = g.copy()

        if "turn" in g.columns:
            g["_turn_sort"] = pd.to_numeric(g["turn"], errors="coerce")
            g["_local_sort"] = pd.to_numeric(g.get("local_index", ""), errors="coerce")
            g = g.sort_values(["_turn_sort", "_local_sort", "arg_id"], na_position="last")

        motion = str(g["motion"].iloc[0])
        args = []

        for _, r in g.iterrows():
            args.append(
                {
                    "arg_id": str(r["arg_id"]),
                    "side": str(r.get("side", "")),
                    "angle": str(r.get("angle", "")),
                    "turn": r.get("turn", ""),
                    "generator_model": str(r.get("generator_model", "")),
                    "text": clean_text(r[text_col]),
                }
            )

        debates.append(
            {
                "setting": str(setting),
                "debate_id": str(debate_id),
                "motion": motion,
                "arguments": args,
                "expected_ids": [a["arg_id"] for a in args],
            }
        )

    return debates


# -----------------------------
# OpenRouter calls
# -----------------------------

async def call_openrouter(
    session: aiohttp.ClientSession,
    model: str,
    system_prompt: str,
    user_payload: Dict[str, Any],
    temperature: float,
    max_retries: int,
    timeout_s: int,
) -> Dict[str, Any]:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://openrouter.ai/",
        "X-Title": "GRASP ranking generation",
    }

    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
    }

    last_err = None

    for attempt in range(max_retries):
        try:
            async with session.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=timeout_s),
            ) as resp:
                raw = await resp.text()

                if resp.status == 429 or resp.status >= 500:
                    wait = min(90, (2 ** attempt) + random.random())
                    last_err = RuntimeError(f"HTTP {resp.status}: {raw[:500]}")
                    await asyncio.sleep(wait)
                    continue

                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:1000]}")

                data = json.loads(raw)
                content = data["choices"][0]["message"]["content"]
                parsed = extract_json_object(content)

                return {
                    "parsed": parsed,
                    "raw_content": content,
                    "openrouter_response": data,
                }

        except Exception as e:
            last_err = e
            wait = min(90, (2 ** attempt) + random.random())
            await asyncio.sleep(wait)

    raise RuntimeError(f"OpenRouter call failed after {max_retries} retries: {last_err}")


# -----------------------------
# NLI / W construction
# -----------------------------

def nli_user_payload(attacker_text: str, target_text: str) -> Dict[str, Any]:
    return {
        "task": "Directed attack scoring",
        "argument_a_attacker": attacker_text,
        "argument_b_target": target_text,
        "output_format": {"attack_score": "float in [0,1]"},
        "rules": ["Output JSON only. No markdown. No extra keys."],
    }


async def score_one_pair(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    model: str,
    debate: Dict[str, Any],
    a: Dict[str, Any],
    b: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    async with sem:
        started = time.time()

        try:
            result = await call_openrouter(
                session=session,
                model=model,
                system_prompt=NLI_SYSTEM,
                user_payload=nli_user_payload(a["text"], b["text"]),
                temperature=args.temperature,
                max_retries=args.max_retries,
                timeout_s=args.timeout_s,
            )

            parsed = result["parsed"]
            score = float(parsed.get("attack_score", 0.0))
            score = max(0.0, min(1.0, score))

            return {
                "status": "ok",
                "nli_model": model,
                "setting": debate["setting"],
                "debate_id": debate["debate_id"],
                "a_id": a["arg_id"],
                "b_id": b["arg_id"],
                "attack_score": score,
                "elapsed_s": time.time() - started,
            }

        except Exception as e:
            return {
                "status": "error",
                "nli_model": model,
                "setting": debate["setting"],
                "debate_id": debate["debate_id"],
                "a_id": a["arg_id"],
                "b_id": b["arg_id"],
                "error": repr(e),
                "elapsed_s": time.time() - started,
            }


async def run_nli_for_model(
    model: str,
    debates: List[Dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    out_path = out_dir / f"nli_pairs_{safe_name(model)}.parquet"
    fail_path = out_dir / f"nli_failures_{safe_name(model)}.parquet"

    if out_path.exists() and not args.overwrite:
        print(f"[NLI] Loading cached {out_path}")
        return pd.read_parquet(out_path)

    sem = asyncio.Semaphore(args.nli_concurrency)
    connector = aiohttp.TCPConnector(limit=args.nli_concurrency)

    jobs = []
    async with aiohttp.ClientSession(connector=connector) as session:
        for debate in debates:
            arg_list = debate["arguments"]
            for a in arg_list:
                for b in arg_list:
                    if a["arg_id"] == b["arg_id"]:
                        continue
                    jobs.append(
                        score_one_pair(
                            session=session,
                            sem=sem,
                            model=model,
                            debate=debate,
                            a=a,
                            b=b,
                            args=args,
                        )
                    )

        print(f"[NLI] {model}: {len(jobs)} ordered pairs")
        results = await tqdm_asyncio.gather(*jobs)

    ok = [r for r in results if r["status"] == "ok"]
    bad = [r for r in results if r["status"] != "ok"]

    df_ok = pd.DataFrame(ok).drop(columns=["status"], errors="ignore")
    df_bad = pd.DataFrame(bad)

    if not df_ok.empty:
        df_ok.to_parquet(out_path, index=False)
    if not df_bad.empty:
        df_bad.to_parquet(fail_path, index=False)

    print(f"[NLI] {model}: ok={len(df_ok)}, errors={len(df_bad)}")
    return df_ok


# -----------------------------
# GRASP variants
# -----------------------------

def build_W(pair_df: pd.DataFrame, arg_ids: List[str]) -> np.ndarray:
    idx = {a: i for i, a in enumerate(arg_ids)}
    n = len(arg_ids)
    W = np.zeros((n, n), dtype=np.float64)

    for row in pair_df.itertuples(index=False):
        i = idx.get(str(row.a_id))
        j = idx.get(str(row.b_id))
        if i is None or j is None or i == j:
            continue
        W[i, j] = float(row.attack_score)

    return W


def normalize_W(W: np.ndarray, variant: str, eps: float = 1e-12) -> np.ndarray:
    W = np.array(W, dtype=np.float64, copy=True)

    if variant in {"grasp", "grasp_winf_dnorm", "grasp_w1_dnorm"}:
        # For dnorm variants, W normalization is handled below.
        if variant == "grasp":
            return W

    if variant in {"grasp_winf", "grasp_winf_dnorm"}:
        scale = np.max(np.abs(W))
        if scale > eps:
            W = W / scale
        return W

    if variant in {"grasp_w1", "grasp_w1_dnorm"}:
        scale = np.max(np.sum(np.abs(W), axis=0))
        if scale > eps:
            W = W / scale
        return W

    raise ValueError(f"Unknown GRASP variant: {variant}")


def normalize_D(D: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    D = np.array(D, dtype=np.float64, copy=True)
    scale = np.max(np.abs(D))
    if scale > eps:
        D = D / scale
    return D


def prepare_W_D(W_raw: np.ndarray, variant: str) -> Tuple[np.ndarray, np.ndarray]:
    if variant == "grasp":
        W = np.array(W_raw, dtype=np.float64, copy=True)
        D = W @ W
        return W, D

    if variant == "grasp_winf":
        W = normalize_W(W_raw, "grasp_winf")
        D = W @ W
        return W, D

    if variant == "grasp_w1":
        W = normalize_W(W_raw, "grasp_w1")
        D = W @ W
        return W, D

    if variant == "grasp_winf_dnorm":
        W = normalize_W(W_raw, "grasp_winf")
        D = normalize_D(W @ W)
        return W, D

    if variant == "grasp_w1_dnorm":
        W = normalize_W(W_raw, "grasp_w1")
        D = normalize_D(W @ W)
        return W, D

    raise ValueError(f"Unknown variant: {variant}")


def run_grasp_operator(
    W: np.ndarray,
    D: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    max_iter: int,
    tol: float,
) -> Tuple[np.ndarray, int, bool]:
    n = W.shape[0]
    s = np.ones(n, dtype=np.float64)

    for it in range(1, max_iter + 1):
        attack = W.T @ s
        defense = D.T @ s

        Gs = (1.0 + beta * defense) / (1.0 + alpha * attack)
        s_new = (1.0 - gamma) * s + gamma * Gs

        if np.max(np.abs(s_new - s)) < tol:
            return s_new, it, True

        s = s_new

    return s, max_iter, False


def compute_grasp_rankings_for_model(
    model: str,
    nli_df: pd.DataFrame,
    debates: List[Dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
) -> None:
    nli_groups = {
        (str(s), str(d)): g.copy()
        for (s, d), g in nli_df.groupby(["setting", "debate_id"], sort=False)
    }

    for variant in GRASP_VARIANTS:
        rows = []

        for debate in debates:
            key = (debate["setting"], debate["debate_id"])
            if key not in nli_groups:
                continue

            arg_ids = debate["expected_ids"]
            W_raw = build_W(nli_groups[key], arg_ids)
            W, D = prepare_W_D(W_raw, variant)

            scores, iters, converged = run_grasp_operator(
                W=W,
                D=D,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
                max_iter=args.grasp_max_iter,
                tol=args.grasp_tol,
            )

            order = np.argsort(-scores)
            ranking = [arg_ids[i] for i in order]

            rows.append(
                {
                    "method": variant,
                    "nli_model": model,
                    "model": model,
                    "setting": debate["setting"],
                    "debate_id": debate["debate_id"],
                    "motion": debate["motion"],
                    "n_args": len(arg_ids),
                    "grasp_alpha": args.alpha,
                    "grasp_beta": args.beta,
                    "grasp_gamma": args.gamma,
                    "iters": iters,
                    "converged": converged,
                    "scores": scores.tolist(),
                    "ranking": ranking,
                }
            )

        df = pd.DataFrame(rows)
        out_path = out_dir / f"{variant}_rankings_{safe_name(model)}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"[{variant}] wrote {out_path} rows={len(df)}")


# -----------------------------
# RAW and RAW+SS
# -----------------------------

def direct_ranking_payload(motion: str, debate_args: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "task": "Rank debate arguments by strength for the motion.",
        "motion": motion,
        "arguments": [
            {
                "id": a["arg_id"],
                "side": a.get("side", ""),
                "angle": a.get("angle", ""),
                "turn": a.get("turn", ""),
                "text": a["text"],
            }
            for a in debate_args
        ],
        "output_requirements": [
            "Return ONLY a JSON object.",
            "No markdown, no code fences, no commentary.",
            "Schema: {\"ranking\": [\"<arg_id>\", ...]}",
            "ranking must contain each input id exactly once.",
        ],
    }


def raw_ss_payload(motion: str, debate_args: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "task": "Rank debate arguments by structural sufficiency.",
        "motion": motion,
        "definition": STRUCTURAL_SUFFICIENCY_TEXT,
        "arguments": [
            {
                "id": a["arg_id"],
                "side": a.get("side", ""),
                "angle": a.get("angle", ""),
                "turn": a.get("turn", ""),
                "text": a["text"],
            }
            for a in debate_args
        ],
        "output_requirements": [
            "Return ONLY a JSON object.",
            "No markdown, no code fences, no commentary.",
            "Schema: {\"ranking\": [\"<arg_id>\", ...]}",
            "ranking must contain each input id exactly once.",
        ],
    }


def direct_output_path(out_dir: Path, method: str, debate: Dict[str, Any], model: str) -> Path:
    return (
        out_dir
        / method
        / debate["setting"]
        / debate["debate_id"]
        / f"{safe_name(model)}.json"
    )


async def rank_one_debate(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    method: str,
    model: str,
    debate: Dict[str, Any],
    out_dir: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    out_path = direct_output_path(out_dir, method, debate, model)
    if out_path.exists() and not args.overwrite:
        return {"status": "skipped", "path": str(out_path)}

    if method == "raw":
        system_prompt = RAW_SYSTEM
        payload = direct_ranking_payload(debate["motion"], debate["arguments"])
        method_name = "RAW"
    elif method == "raw_ss":
        system_prompt = RAW_SS_SYSTEM
        payload = raw_ss_payload(debate["motion"], debate["arguments"])
        method_name = "RAW+SS"
    else:
        raise ValueError(method)

    async with sem:
        started = time.time()

        try:
            result = await call_openrouter(
                session=session,
                model=model,
                system_prompt=system_prompt,
                user_payload=payload,
                temperature=args.temperature,
                max_retries=args.max_retries,
                timeout_s=args.timeout_s,
            )

            parsed = result["parsed"]
            ranking = validate_ranking(parsed.get("ranking", []), debate["expected_ids"])

            raw_ranking = parsed.get("ranking", [])
            expected_set = set(debate["expected_ids"])
            raw_match_frac = 0.0
            if isinstance(raw_ranking, list) and raw_ranking:
                raw_match_frac = sum(str(x) in expected_set for x in raw_ranking) / len(raw_ranking)

            record = {
                "method": method_name,
                "model": model,
                "setting": debate["setting"],
                "debate_id": debate["debate_id"],
                "motion": debate["motion"],
                "num_arguments": len(debate["arguments"]),
                "ranking": ranking,
                "raw_parsed": parsed,
                "raw_content": result["raw_content"],
                "raw_match_frac": raw_match_frac,
                "elapsed_s": time.time() - started,
            }

            write_json(out_path, record)

            return {
                "status": "ok",
                "path": str(out_path),
                "method": method,
                "model": model,
                "debate_id": debate["debate_id"],
            }

        except Exception as e:
            err_path = out_path.with_suffix(".error.json")
            err_record = {
                "method": method_name,
                "model": model,
                "setting": debate["setting"],
                "debate_id": debate["debate_id"],
                "error": repr(e),
                "elapsed_s": time.time() - started,
            }
            write_json(err_path, err_record)

            return {
                "status": "error",
                "path": str(err_path),
                "method": method,
                "model": model,
                "debate_id": debate["debate_id"],
                "error": repr(e),
            }


async def run_direct_rankings(
    method: str,
    models: List[str],
    debates: List[Dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
) -> None:
    sem = asyncio.Semaphore(args.rank_concurrency)
    connector = aiohttp.TCPConnector(limit=args.rank_concurrency)

    jobs = []
    async with aiohttp.ClientSession(connector=connector) as session:
        for debate in debates:
            for model in models:
                jobs.append(
                    rank_one_debate(
                        session=session,
                        sem=sem,
                        method=method,
                        model=model,
                        debate=debate,
                        out_dir=out_dir,
                        args=args,
                    )
                )

        print(f"[{method}] jobs: {len(jobs)}")
        results = await tqdm_asyncio.gather(*jobs)

    print(
        f"[{method}] ok={sum(r['status'] == 'ok' for r in results)}, "
        f"skipped={sum(r['status'] == 'skipped' for r in results)}, "
        f"errors={sum(r['status'] == 'error' for r in results)}"
    )


# -----------------------------
# Main
# -----------------------------

async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_metadata(args)
    if args.max_debates is not None:
        keep = (
            df[["setting", "debate_id"]]
            .drop_duplicates()
            .head(args.max_debates)
        )
        df = df.merge(keep, on=["setting", "debate_id"], how="inner")

    debates = build_debates(df, use_full_text=args.use_full_text)

    models = DEFAULT_JUDGE_MODELS
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]

    methods = {m.strip().lower() for m in args.methods.split(",") if m.strip()}

    print("Output:", out_dir)
    print("Rows:", len(df))
    print("Debates:", len(debates))
    print("Models:", models)
    print("Methods:", methods)

    if "grasp" in methods:
        for model in models:
            nli_df = await run_nli_for_model(
                model=model,
                debates=debates,
                out_dir=out_dir,
                args=args,
            )
            compute_grasp_rankings_for_model(
                model=model,
                nli_df=nli_df,
                debates=debates,
                out_dir=out_dir,
                args=args,
            )

    if "raw" in methods:
        await run_direct_rankings(
            method="raw",
            models=models,
            debates=debates,
            out_dir=out_dir,
            args=args,
        )

    if "raw_ss" in methods or "raw+ss" in methods:
        await run_direct_rankings(
            method="raw_ss",
            models=models,
            debates=debates,
            out_dir=out_dir,
            args=args,
        )

    summary = {
        "out_dir": str(out_dir),
        "n_rows": int(len(df)),
        "n_debates": int(len(debates)),
        "models": models,
        "methods": sorted(methods),
        "grasp_variants": GRASP_VARIANTS,
        "alpha": args.alpha,
        "beta": args.beta,
        "gamma": args.gamma,
        "temperature": args.temperature,
    }

    write_json(out_dir / "summary.json", summary)
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate RAW, RAW+SS, and GRASP rankings.")

    p.add_argument("--input", type=str, default=None, help="Optional combined rows file.")
    p.add_argument("--pool-path", type=str, default=None, help="Path to pool_rows.parquet.")
    p.add_argument("--mt-path", type=str, default=None, help="Path to multiturn_rows.parquet.")
    p.add_argument("--out-dir", type=str, default="ranking_outputs")

    p.add_argument("--methods", type=str, default="grasp,raw,raw_ss")
    p.add_argument("--models", type=str, default=None)
    p.add_argument("--max-debates", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--use-full-text", action="store_true")

    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-retries", type=int, default=10)
    p.add_argument("--timeout-s", type=int, default=180)

    p.add_argument("--nli-concurrency", type=int, default=40)
    p.add_argument("--rank-concurrency", type=int, default=10)

    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.6)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--grasp-max-iter", type=int, default=300)
    p.add_argument("--grasp-tol", type=float, default=1e-8)

    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))