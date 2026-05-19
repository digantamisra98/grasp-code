#!/usr/bin/env python3
# 01_build_structdebate_openrouter.py
#
# Construct STRUCTDEBATE using OpenRouter.
#
# Outputs:
#   structdebate_raw/pool_rows.parquet
#   structdebate_raw/multiturn_rows.parquet
#   structdebate_raw/pool_rows.jsonl
#   structdebate_raw/multiturn_rows.jsonl
#   structdebate_raw/generation_failures.jsonl
#   structdebate_raw/summary.json
#
# Usage:
#   export OPENROUTER_API_KEY="..."
#   python supplementary/code/01_build_structdebate_openrouter.py \
#       --motions-file supplementary/assets/motions_50.txt \
#       --out-dir structdebate_raw \
#       --concurrency 10

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
import pandas as pd
from tqdm.asyncio import tqdm_asyncio


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

GENERATOR_MODELS = [
    "openai/gpt-5.2-pro",
    "anthropic/claude-opus-4.5",
    "mistralai/mistral-small-creative",
    "qwen/qwen3-max",
    "x-ai/grok-4",
]

ANGLES = [
    "Economic",
    "Legal",
    "Moral",
    "Political",
    "Social",
    "Technological",
]

SIDES = ["Pro", "Con"]


# -----------------------------
# General utilities
# -----------------------------

def stable_id(text: str, n: int = 10) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:n]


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
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def truncate_text(s: str, max_chars: int) -> str:
    s = clean_text(s)
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    return s[:max_chars].rsplit(" ", 1)[0] + " ..."


def load_motions(path: Path) -> List[str]:
    motions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        motions.append(line)
    if not motions:
        raise RuntimeError(f"No motions found in {path}")
    return motions


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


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
        candidate = text[start:end + 1]
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Could not parse JSON object from response: {text[:500]}")


def normalize_argument_list(obj: Dict[str, Any], expected_n: int) -> List[str]:
    args = obj.get("arguments", [])
    if not isinstance(args, list):
        args = []

    out = []
    for x in args:
        if isinstance(x, str):
            t = clean_text(x)
        elif isinstance(x, dict):
            t = clean_text(x.get("text", ""))
        else:
            t = ""

        if t:
            out.append(t)

    # Keep at most expected_n; if fewer are produced, caller records short output.
    return out[:expected_n]


# -----------------------------
# OpenRouter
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
        "X-Title": "STRUCTDEBATE construction",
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
# Prompt construction
# -----------------------------

POOL_SYSTEM = (
    "You generate concise debate arguments for controlled research. "
    "Follow the requested side and angle exactly. "
    "Return ONLY valid JSON."
)

MULTITURN_SYSTEM = (
    "You generate one debate argument in a controlled multi-turn debate. "
    "The argument should respond to the previous debate context when relevant, "
    "while staying on the requested side and angle. "
    "Return ONLY valid JSON."
)


def pool_user_payload(
    motion: str,
    side: str,
    angle: str,
    n_arguments: int,
    min_words: int,
    max_words: int,
) -> Dict[str, Any]:
    return {
        "task": "Generate independent debate arguments.",
        "motion": motion,
        "side": side,
        "angle": angle,
        "n_arguments": n_arguments,
        "requirements": [
            f"Each argument should be {min_words}-{max_words} words.",
            "Arguments should be distinct from one another.",
            "Each argument should focus on the requested angle.",
            "Do not include bullet labels inside the argument text.",
            "Do not mention that you are an AI model.",
        ],
        "output_schema": {
            "arguments": ["<argument text>", "..."]
        },
        "output_requirements": [
            "Return ONLY a JSON object.",
            "No markdown, no code fences, no commentary.",
        ],
    }


def multiturn_user_payload(
    motion: str,
    side: str,
    angle: str,
    turn_index: int,
    previous_turns: List[Dict[str, str]],
    min_words: int,
    max_words: int,
) -> Dict[str, Any]:
    return {
        "task": "Generate the next argument in a multi-turn debate.",
        "motion": motion,
        "side": side,
        "angle": angle,
        "turn_index": turn_index,
        "previous_turns": previous_turns,
        "requirements": [
            f"Generate exactly one argument of {min_words}-{max_words} words.",
            "The argument should engage with the previous debate context when relevant.",
            "The argument should remain on the requested side and angle.",
            "Do not include labels such as PRO, CON, or TURN in the argument text.",
            "Do not mention that you are an AI model.",
        ],
        "output_schema": {
            "arguments": ["<single argument text>"]
        },
        "output_requirements": [
            "Return ONLY a JSON object.",
            "No markdown, no code fences, no commentary.",
        ],
    }


# -----------------------------
# Pool generation
# -----------------------------

async def generate_pool_cell(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    model: str,
    motion_index: int,
    motion: str,
    side: str,
    angle: str,
    n_arguments: int,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    async with sem:
        started = time.time()
        try:
            result = await call_openrouter(
                session=session,
                model=model,
                system_prompt=POOL_SYSTEM,
                user_payload=pool_user_payload(
                    motion=motion,
                    side=side,
                    angle=angle,
                    n_arguments=n_arguments,
                    min_words=args.pool_min_words,
                    max_words=args.pool_max_words,
                ),
                temperature=args.temperature,
                max_retries=args.max_retries,
                timeout_s=args.timeout_s,
            )

            arguments = normalize_argument_list(result["parsed"], expected_n=n_arguments)

            return {
                "status": "ok",
                "setting": "pool",
                "generator_model": model,
                "motion_index": motion_index,
                "motion": motion,
                "side": side,
                "angle": angle,
                "arguments": arguments,
                "raw_content": result["raw_content"],
                "elapsed_s": time.time() - started,
            }

        except Exception as e:
            return {
                "status": "error",
                "setting": "pool",
                "generator_model": model,
                "motion_index": motion_index,
                "motion": motion,
                "side": side,
                "angle": angle,
                "error": repr(e),
                "elapsed_s": time.time() - started,
            }


def pool_records_from_results(
    results: List[Dict[str, Any]],
    text_trunc_chars: int,
) -> List[Dict[str, Any]]:
    rows = []
    debate_counter = 0

    # One pool debate per motion.
    motion_to_debate_id = {}
    for r in results:
        if r["status"] != "ok":
            continue
        mi = int(r["motion_index"])
        if mi not in motion_to_debate_id:
            motion_to_debate_id[mi] = f"pool_{len(motion_to_debate_id):03d}"

    for r in results:
        if r["status"] != "ok":
            continue

        debate_id = motion_to_debate_id[int(r["motion_index"])]
        model_safe = safe_name(r["generator_model"])

        for local_idx, text in enumerate(r["arguments"]):
            arg_id = (
                f"pool::{debate_id}::{r['side']}::{r['angle']}::"
                f"{model_safe}::{local_idx}"
            )
            rows.append(
                {
                    "setting": "pool",
                    "debate_id": debate_id,
                    "motion_index": int(r["motion_index"]),
                    "motion": r["motion"],
                    "generator_model": r["generator_model"],
                    "side": r["side"],
                    "angle": r["angle"],
                    "turn": -1,
                    "local_index": local_idx,
                    "arg_id": arg_id,
                    "text": clean_text(text),
                    "text_trunc": truncate_text(text, text_trunc_chars),
                }
            )

    return rows


async def run_pool_generation(
    motions: List[str],
    models: List[str],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    jobs = []
    sem = asyncio.Semaphore(args.concurrency)
    connector = aiohttp.TCPConnector(limit=args.concurrency)

    async with aiohttp.ClientSession(connector=connector) as session:
        for motion_index, motion in enumerate(motions):
            for model in models:
                for side in SIDES:
                    for angle in ANGLES:
                        jobs.append(
                            generate_pool_cell(
                                session=session,
                                sem=sem,
                                model=model,
                                motion_index=motion_index,
                                motion=motion,
                                side=side,
                                angle=angle,
                                n_arguments=args.pool_args_per_cell,
                                args=args,
                            )
                        )

        print(f"[pool] jobs: {len(jobs)}")
        results = await tqdm_asyncio.gather(*jobs)

    return list(results)


# -----------------------------
# Multi-turn generation
# -----------------------------

async def generate_one_multiturn_argument(
    session: aiohttp.ClientSession,
    model: str,
    motion: str,
    side: str,
    angle: str,
    turn_index: int,
    previous_turns: List[Dict[str, str]],
    args: argparse.Namespace,
) -> str:
    result = await call_openrouter(
        session=session,
        model=model,
        system_prompt=MULTITURN_SYSTEM,
        user_payload=multiturn_user_payload(
            motion=motion,
            side=side,
            angle=angle,
            turn_index=turn_index,
            previous_turns=previous_turns,
            min_words=args.mt_min_words,
            max_words=args.mt_max_words,
        ),
        temperature=args.temperature,
        max_retries=args.max_retries,
        timeout_s=args.timeout_s,
    )

    arguments = normalize_argument_list(result["parsed"], expected_n=1)
    if not arguments:
        raise RuntimeError("Model returned no argument.")
    return arguments[0]


async def generate_multiturn_debate(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    motion_index: int,
    motion: str,
    model: str,
    debate_rep: int,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    async with sem:
        started = time.time()
        debate_id = f"mt_{motion_index:03d}_{safe_name(model)}_{debate_rep:02d}"

        try:
            rows = []
            previous_turns: List[Dict[str, str]] = []

            for turn in range(args.mt_turns):
                side = SIDES[turn % 2]
                angle = ANGLES[turn % len(ANGLES)]

                text = await generate_one_multiturn_argument(
                    session=session,
                    model=model,
                    motion=motion,
                    side=side,
                    angle=angle,
                    turn_index=turn,
                    previous_turns=previous_turns[-args.mt_context_turns:],
                    args=args,
                )

                arg_id = f"multiturn::{debate_id}::{turn:02d}::{side}::{angle}"

                row = {
                    "setting": "multiturn",
                    "debate_id": debate_id,
                    "motion_index": motion_index,
                    "motion": motion,
                    "generator_model": model,
                    "side": side,
                    "angle": angle,
                    "turn": turn,
                    "local_index": turn,
                    "arg_id": arg_id,
                    "text": clean_text(text),
                    "text_trunc": truncate_text(text, args.text_trunc_chars),
                }
                rows.append(row)

                previous_turns.append(
                    {
                        "turn": str(turn),
                        "side": side,
                        "angle": angle,
                        "text": clean_text(text),
                    }
                )

            return {
                "status": "ok",
                "setting": "multiturn",
                "debate_id": debate_id,
                "generator_model": model,
                "motion_index": motion_index,
                "motion": motion,
                "rows": rows,
                "elapsed_s": time.time() - started,
            }

        except Exception as e:
            return {
                "status": "error",
                "setting": "multiturn",
                "debate_id": debate_id,
                "generator_model": model,
                "motion_index": motion_index,
                "motion": motion,
                "error": repr(e),
                "elapsed_s": time.time() - started,
            }


async def run_multiturn_generation(
    motions: List[str],
    models: List[str],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    jobs = []
    sem = asyncio.Semaphore(args.mt_debate_concurrency)
    connector = aiohttp.TCPConnector(limit=args.mt_debate_concurrency)

    async with aiohttp.ClientSession(connector=connector) as session:
        for motion_index, motion in enumerate(motions):
            for model in models:
                for rep in range(args.mt_reps_per_motion_model):
                    jobs.append(
                        generate_multiturn_debate(
                            session=session,
                            sem=sem,
                            motion_index=motion_index,
                            motion=motion,
                            model=model,
                            debate_rep=rep,
                            args=args,
                        )
                    )

        print(f"[multiturn] debate jobs: {len(jobs)}")
        results = await tqdm_asyncio.gather(*jobs)

    return list(results)


def multiturn_records_from_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for r in results:
        if r["status"] == "ok":
            rows.extend(r["rows"])
    return rows


# -----------------------------
# Main
# -----------------------------

async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    motions = load_motions(Path(args.motions_file))
    if args.max_motions is not None:
        motions = motions[:args.max_motions]

    models = GENERATOR_MODELS
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]

    print("Motions:", len(motions))
    print("Models:", models)
    print("Output:", out_dir)

    all_failures = []

    if args.only in {"all", "pool"}:
        pool_results = await run_pool_generation(motions, models, args)
        pool_failures = [r for r in pool_results if r["status"] != "ok"]
        all_failures.extend(pool_failures)

        pool_rows = pool_records_from_results(
            pool_results,
            text_trunc_chars=args.text_trunc_chars,
        )

        pool_df = pd.DataFrame(pool_rows)
        pool_df.to_parquet(out_dir / "pool_rows.parquet", index=False)
        pool_df.to_csv(out_dir / "pool_rows.csv", index=False)
        write_jsonl(out_dir / "pool_rows.jsonl", pool_rows)

        print(f"[pool] rows: {len(pool_df)}")
        if pool_failures:
            print(f"[pool] failures: {len(pool_failures)}")

    if args.only in {"all", "multiturn"}:
        mt_results = await run_multiturn_generation(motions, models, args)
        mt_failures = [r for r in mt_results if r["status"] != "ok"]
        all_failures.extend(mt_failures)

        mt_rows = multiturn_records_from_results(mt_results)

        mt_df = pd.DataFrame(mt_rows)
        mt_df.to_parquet(out_dir / "multiturn_rows.parquet", index=False)
        mt_df.to_csv(out_dir / "multiturn_rows.csv", index=False)
        write_jsonl(out_dir / "multiturn_rows.jsonl", mt_rows)

        print(f"[multiturn] rows: {len(mt_df)}")
        if mt_failures:
            print(f"[multiturn] failures: {len(mt_failures)}")

    write_jsonl(out_dir / "generation_failures.jsonl", all_failures)

    summary = {
        "motions_file": args.motions_file,
        "n_motions": len(motions),
        "generator_models": models,
        "angles": ANGLES,
        "sides": SIDES,
        "pool_args_per_cell": args.pool_args_per_cell,
        "mt_turns": args.mt_turns,
        "mt_reps_per_motion_model": args.mt_reps_per_motion_model,
        "temperature": args.temperature,
        "text_trunc_chars": args.text_trunc_chars,
        "n_failures": len(all_failures),
        "out_dir": str(out_dir),
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build STRUCTDEBATE using OpenRouter calls.")

    p.add_argument("--motions-file", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="structdebate_raw")
    p.add_argument("--only", type=str, default="all", choices=["all", "pool", "multiturn"])

    p.add_argument("--models", type=str, default=None)
    p.add_argument("--max-motions", type=int, default=None)

    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-retries", type=int, default=10)
    p.add_argument("--timeout-s", type=int, default=180)
    p.add_argument("--concurrency", type=int, default=10)

    # Pool:
    # 50 motions x 5 models x 2 sides x 6 angles x 2 args = 6000 pool args
    # If you want exactly 2000 pool args, set --pool-args-per-cell 1 and use fewer model/angle cells,
    # or subsample after generation. The paper's current pool setting is 2000 args / 50 debates.
    p.add_argument("--pool-args-per-cell", type=int, default=1)
    p.add_argument("--pool-min-words", type=int, default=35)
    p.add_argument("--pool-max-words", type=int, default=70)

    # Multi-turn:
    # 50 motions x 5 models x 1 rep x 10 turns = 250 debates? No:
    # this gives 250 multi-turn debates and 2500 args if mt_turns=10.
    # To get 5000 args, use --mt-reps-per-motion-model 2.
    p.add_argument("--mt-turns", type=int, default=10)
    p.add_argument("--mt-reps-per-motion-model", type=int, default=1)
    p.add_argument("--mt-context-turns", type=int, default=4)
    p.add_argument("--mt-debate-concurrency", type=int, default=5)
    p.add_argument("--mt-min-words", type=int, default=70)
    p.add_argument("--mt-max-words", type=int, default=130)

    p.add_argument("--text-trunc-chars", type=int, default=2500)

    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))