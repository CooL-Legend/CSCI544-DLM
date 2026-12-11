"""Oracle@K (K<=5) candidate-selection evaluation on saved E1 (RIG) search trees.

Reuses saved MEDAL and AB-MEDAL search checkpoints at budget B=256 strictly
read-only, extracts up to K=5 distinct candidate states at the original
selection depth d* (no cross-depth backfilling), reuses valid saved Rank-1
completions, completes remaining candidates via deterministic LLaDA confidence
decoding (T=0), and evaluates:
  - Oracle@1 (original reward-selected accuracy)
  - Oracle@3 (primary oracle comparison metric on matched >=3-candidate pools)
  - Oracle@<=5 (secondary oracle metric across up to 5 candidates)
  - Random selection (question-level expected accuracy with bootstrap CIs)
  - Majority voting (most frequent extracted answer)
  - Within-question pairwise reward-ranking accuracy P(Q_R(correct) > Q_R(incorrect))
  - Within-method and between-method statistical comparisons and NFE accounting.
"""

from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dlm_project.decoding import mcts_decoding as medal
from dlm_project.decoding.ab_batch import pack_states, sync
from dlm_project.decoding.common import commit_from_logits
from dlm_project.experiments.artifacts import save_json
from dlm_project.experiments.manifests import digest
from dlm_project.experiments.sweep_report import wilson_interval, write_csv
from dlm_project.tasks.gsm8k.candidate_history import extract_distinct_candidates
from dlm_project.tasks.gsm8k.e0_tokens import decode_output, resolve_termination_tokens
from dlm_project.tasks.gsm8k.evaluation import score_answer
from dlm_project.tasks.gsm8k.experiment_0 import mcnemar_exact_pvalue
from dlm_project.tasks.gsm8k.experiment_protocol import (
    E2_MANIFEST_PATH,
    EXTENDED_MANIFEST_PATH,
    build_prompt,
    example_seed,
    load_shared_protocol,
)

DEFAULT_BUDGET = 256
DEFAULT_MAX_K = 5
DEFAULT_MIN_C = 3
DEFAULT_GEN_LENGTH = 256
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 2026
ORACLE_ARTIFACT_VERSION = "e1_oracle_at_k_v1"

RECOVERABILITY_BUCKETS = (
    "rank1_correct",
    "recoverable_top3",
    "recoverable_4_to_5",
    "missed_in_pool",
)


def state_hash(state_ids: Sequence[int] | torch.Tensor) -> str:
    """Compute canonical SHA-256 state hash matching MCTS/E1 state identity."""
    if isinstance(state_ids, torch.Tensor):
        key = medal._state_key(state_ids)
    else:
        key = tuple(int(tok) for tok in state_ids)
    return hashlib.sha256(repr(key).encode()).hexdigest()


def _load_manifest_order(stage: str) -> Dict[str, int]:
    """Return example_id -> canonical order index if a checked-in manifest matches."""
    order: Dict[str, int] = {}
    candidate_paths = []
    if stage == "evaluation":
        candidate_paths.append(E2_MANIFEST_PATH)
    elif stage == "test":
        candidate_paths.append(EXTENDED_MANIFEST_PATH)
    try:
        common = load_shared_protocol()
        candidate_paths.append(Path(common["data"]["manifest_path"]))
    except Exception:
        pass
    for path in candidate_paths:
        if path and Path(path).is_file():
            try:
                data = json.loads(Path(path).read_text())
                for row in data.get("examples", []):
                    if row.get("stage") == stage and row["example_id"] not in order:
                        order[row["example_id"]] = len(order)
            except Exception:
                continue
    return order


def _candidate_search_roots(data_dir: Path, stage: str, split_subdirs: Sequence[str]) -> List[Tuple[str, Path]]:
    """List candidate root directories containing `<method>/<example_id>/checkpoints/<budget>`."""
    roots: List[Tuple[str, Path]] = []
    for split in split_subdirs:
        for cand in (data_dir / split / stage, data_dir / split):
            if cand.is_dir():
                roots.append((split, cand))
    for label, cand in (
        ("combined", data_dir / "combined_70" / stage),
        ("combined", data_dir / "combined_500" / stage),
        (stage, data_dir / stage),
        ("direct", data_dir),
    ):
        if cand.is_dir():
            roots.append((label, cand))
    return roots


def discover_saved_e1_checkpoints(
    data_dir: Path | str,
    *,
    stage: str = "evaluation",
    budget: int = DEFAULT_BUDGET,
    methods: Sequence[str] = ("medal", "ab_medal"),
    split_subdirs: Sequence[str] = ("canonical_20", "extended_50"),
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Discover saved E1 checkpoint directories read-only in canonical manifest order.

    Deduplicates `(method, example_id)` pairs so split directories (`canonical_20`,
    `extended_50`) take precedence over symlinked combined views.
    """
    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Saved E1 directory does not exist: {data_path}")

    manifest_order = _load_manifest_order(stage)
    seen: Dict[Tuple[str, str], Dict[str, Any]] = {}
    search_roots = _candidate_search_roots(data_path, stage, split_subdirs)

    for split_label, root in search_roots:
        for method in methods:
            method_dir = root / method
            if not method_dir.is_dir():
                continue
            for q_dir in sorted(method_dir.iterdir()):
                if not q_dir.is_dir():
                    continue
                ex_id = q_dir.name
                chk_dir = q_dir / "checkpoints" / str(budget)
                if not ((chk_dir / "tree.json").is_file() and (chk_dir / "metrics.json").is_file()):
                    continue
                key = (method, ex_id)
                if key not in seen:
                    seen[key] = {
                        "method": method,
                        "example_id": ex_id,
                        "split_label": split_label,
                        "budget": int(budget),
                        "question_dir": q_dir,
                        "checkpoint_dir": chk_dir,
                    }

    def _sort_key(rec: Dict[str, Any]) -> Tuple[int, str, int]:
        ex_id = rec["example_id"]
        in_manifest = manifest_order.get(ex_id, 10**9)
        m_idx = list(methods).index(rec["method"]) if rec["method"] in methods else 99
        return (in_manifest, ex_id, m_idx)

    records = sorted(seen.values(), key=_sort_key)
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        ordered_examples: List[str] = []
        for rec in records:
            if rec["example_id"] not in ordered_examples:
                ordered_examples.append(rec["example_id"])
            if len(ordered_examples) >= limit:
                break
        allowed = set(ordered_examples[:limit])
        records = [rec for rec in records if rec["example_id"] in allowed]
    return records


def _normalize_token_ids(raw_token_ids: Any) -> List[int]:
    if isinstance(raw_token_ids, list) and raw_token_ids and isinstance(raw_token_ids[0], list):
        return [int(t) for t in raw_token_ids[0]]
    if isinstance(raw_token_ids, list):
        return [int(t) for t in raw_token_ids]
    return []


def _validate_saved_rank1_completion(
    comp_data: Dict[str, Any],
    rank1_state: Sequence[int],
    prompt_len: int,
    mask_id: Optional[int],
    reference_solution: str,
    default_nfes: int = 0,
) -> Optional[Dict[str, Any]]:
    """Validate saved `completion.json` preserves the Rank-1 partial state and has no masks."""
    if not comp_data:
        return None
    token_ids = _normalize_token_ids(comp_data.get("token_ids"))
    scoring_text = comp_data.get("scoring_text")
    if len(token_ids) != len(rank1_state) or not isinstance(scoring_text, str):
        return None
    if mask_id is not None:
        for idx, tok in enumerate(rank1_state):
            if idx < prompt_len or tok != mask_id:
                if token_ids[idx] != tok:
                    return None
        if any(tok == mask_id for tok in token_ids[prompt_len:]):
            return None
    else:
        if token_ids[:prompt_len] != list(rank1_state[:prompt_len]):
            return None
    rescored = score_answer(scoring_text, reference_solution)
    fallback_nfes = (
        sum(1 for t in rank1_state[prompt_len:] if t == mask_id)
        if mask_id is not None
        else default_nfes
    )
    return {
        "token_ids": token_ids,
        "scoring_text": scoring_text,
        "raw_output": comp_data.get("raw_output", scoring_text),
        "score": rescored,
        "completion_nfes": int(comp_data.get("completion_nfes", fallback_nfes)),
        "completion_wall_seconds": float(comp_data.get("completion_wall_seconds", 0.0) or 0.0),
    }


def extract_oracle_candidate_pool(
    checkpoint_dir: Path | str,
    *,
    max_k: int = DEFAULT_MAX_K,
    min_c: int = DEFAULT_MIN_C,
    gen_length: int = DEFAULT_GEN_LENGTH,
    mask_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract strict-d* top-K candidate pool from a saved E1 checkpoint directory."""
    chk_dir = Path(checkpoint_dir)
    q_dir = chk_dir.parent.parent
    tree_data = json.loads((chk_dir / "tree.json").read_text())
    metrics_data = json.loads((chk_dir / "metrics.json").read_text())
    sel_file = chk_dir / "selection.json"
    sel_data = json.loads(sel_file.read_text()) if sel_file.is_file() else {}
    comp_file = chk_dir / "completion.json"
    comp_data = json.loads(comp_file.read_text()) if comp_file.is_file() else {}
    prompt_file = q_dir / "prompt.json"
    prompt_data = json.loads(prompt_file.read_text()) if prompt_file.is_file() else {}

    extracted = extract_distinct_candidates(tree_data, min_c=min_c, selection_record=sel_data)
    all_candidates = extracted["candidates"]
    if not all_candidates:
        raise ValueError(f"No evaluated candidates found in {chk_dir / 'tree.json'}")

    selected_id = sel_data.get("selected_node_id", metrics_data.get("selected_node_id"))
    if selected_id is not None and all_candidates[0]["node_id"] != selected_id:
        raise ValueError(
            f"Rank-1 mismatch in {chk_dir}: extracted node {all_candidates[0]['node_id']} "
            f"!= saved selected_node_id {selected_id}"
        )

    resolved_gen_len = int(prompt_data.get("gen_length", gen_length))
    resolved_mask_id = mask_id if mask_id is not None else prompt_data.get("mask_id")
    prompt_ids = prompt_data.get("prompt_ids")

    pool_raw = all_candidates[:max_k]
    first_state = pool_raw[0].get("state")
    if not isinstance(first_state, list) or len(first_state) <= resolved_gen_len:
        raise ValueError(f"Missing or malformed state tensor in {chk_dir / 'tree.json'}")
    prompt_len = len(prompt_ids) if prompt_ids is not None else (len(first_state) - resolved_gen_len)

    pool: List[Dict[str, Any]] = []
    for rank, cand in enumerate(pool_raw, start=1):
        state_list = cand.get("state")
        if not isinstance(state_list, list) or len(state_list) != prompt_len + resolved_gen_len:
            raise ValueError(
                f"Candidate node {cand['node_id']} state length {len(state_list) if isinstance(state_list, list) else None} "
                f"!= expected {prompt_len + resolved_gen_len} in {chk_dir}"
            )
        if prompt_ids is not None and state_list[:prompt_len] != prompt_ids:
            raise ValueError(f"Prompt prefix mismatch on node {cand['node_id']} in {chk_dir}")
        computed_hash = state_hash(state_list)
        if cand.get("state_hash") and cand["state_hash"] != computed_hash:
            raise ValueError(f"State hash mismatch on node {cand['node_id']} in {chk_dir}")

        remaining_masks = (
            sum(1 for t in state_list[prompt_len:] if t == resolved_mask_id)
            if resolved_mask_id is not None
            else (resolved_gen_len - int(cand["depth"]))
        )
        pool.append({
            "reward_rank": rank,
            "node_id": int(cand["node_id"]),
            "depth": int(cand["depth"]),
            "state_hash": computed_hash,
            "state": [int(t) for t in state_list],
            "visits": int(cand.get("visits", 0)),
            "mean_reward": float(cand.get("mean_reward", 0.0)),
            "immediate_reward": None if cand.get("immediate_reward") is None else float(cand["immediate_reward"]),
            "evaluation_order": cand.get("evaluation_order"),
            "action": cand.get("action"),
            "is_selected": rank == 1,
            "is_shortlist": rank <= min_c,
            "remaining_masks": int(remaining_masks),
        })

    ref_solution = metrics_data.get("reference_solution") or (prompt_data.get("example") or {}).get("reference_solution")
    if not ref_solution:
        if metrics_data.get("reference_answer") is not None:
            ref_solution = f"#### {metrics_data['reference_answer']}"
        else:
            raise ValueError(f"Missing reference_solution/reference_answer in {chk_dir / 'metrics.json'}")
    saved_rank1 = _validate_saved_rank1_completion(
        comp_data,
        pool[0]["state"],
        prompt_len,
        resolved_mask_id,
        ref_solution,
        default_nfes=pool[0]["remaining_masks"],
    )

    recorded_exact = metrics_data.get("exact_match")
    recorded_pred = metrics_data.get("predicted_answer")
    rank1_matches_e1_exact = (
        bool(saved_rank1["score"]["exact_match"]) == bool(recorded_exact)
        if saved_rank1 is not None and recorded_exact is not None
        else None
    )
    rank1_matches_e1_pred = (
        saved_rank1["score"]["predicted_answer"] == recorded_pred
        if saved_rank1 is not None
        else None
    )

    row_id = metrics_data.get("row_id")
    if row_id is None:
        row_id = (prompt_data.get("example") or {}).get("row_id")
    if row_id is None and ":" in str(metrics_data.get("example_id", "")):
        try:
            row_id = int(str(metrics_data["example_id"]).split(":")[-1])
        except ValueError:
            row_id = 0
    seed = int(prompt_data.get("seed", example_seed(int(row_id or 0))))

    return {
        "example_id": metrics_data.get("example_id") or tree_data.get("example_id"),
        "row_id": int(row_id or 0),
        "seed": seed,
        "method": metrics_data.get("method") or tree_data.get("method"),
        "search_budget": int(metrics_data.get("search_budget") or tree_data.get("budget") or DEFAULT_BUDGET),
        "reward_mode": metrics_data.get("reward_mode", "normalized_ig"),
        "question": metrics_data.get("question") or (prompt_data.get("example") or {}).get("question", ""),
        "reference_solution": ref_solution,
        "reference_answer": metrics_data.get("reference_answer") or score_answer("", ref_solution)["reference_answer"],
        "recorded_e1_exact_match": None if recorded_exact is None else bool(recorded_exact),
        "recorded_e1_predicted_answer": recorded_pred,
        "recorded_e1_completion_nfes": metrics_data.get("completion_nfes"),
        "search_nfes": int(metrics_data.get("search_nfes", tree_data.get("budget", DEFAULT_BUDGET))),
        "selected_depth": int(extracted["candidate_depth"]),
        "total_distinct_at_d_star": int(extracted["candidate_count"]),
        "distinct_candidates_by_depth": extracted["distinct_candidates_by_depth"],
        "max_depth_reached": int(extracted["max_depth_reached"]),
        "prompt_len": int(prompt_len),
        "gen_length": int(resolved_gen_len),
        "pool_size": len(pool),
        "pool": pool,
        "saved_rank1_completion": saved_rank1,
        "rank1_matches_original_e1_exact_match": rank1_matches_e1_exact,
        "rank1_matches_original_e1_answer": rank1_matches_e1_pred,
        "source_checkpoint_dir": str(chk_dir),
    }


def audit_candidate_pools(
    checkpoint_records: Sequence[Dict[str, Any]],
    *,
    max_k: int = DEFAULT_MAX_K,
    min_c: int = DEFAULT_MIN_C,
    gen_length: int = DEFAULT_GEN_LENGTH,
    mask_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Perform zero-GPU pre-flight audit of candidate coverage, Rank-1 validity, and NFEs."""
    extracted_records: List[Dict[str, Any]] = []
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in checkpoint_records:
        info = extract_oracle_candidate_pool(
            rec["checkpoint_dir"], max_k=max_k, min_c=min_c, gen_length=gen_length, mask_id=mask_id
        )
        info["split_label"] = rec.get("split_label", "")
        extracted_records.append(info)
        by_method[info["method"]].append(info)

    method_summaries: Dict[str, Dict[str, Any]] = {}
    for method, items in sorted(by_method.items()):
        n = len(items)
        size_counts = Counter(item["pool_size"] for item in items)
        reusable = sum(1 for item in items if item["saved_rank1_completion"] is not None)
        e1_exact_matches = [item["rank1_matches_original_e1_exact_match"] for item in items if item["rank1_matches_original_e1_exact_match"] is not None]
        recorded_correct = sum(1 for item in items if item["recorded_e1_exact_match"])
        additional_nfes_le5 = sum(sum(c["remaining_masks"] for c in item["pool"][1:]) for item in items)
        additional_nfes_3 = sum(sum(c["remaining_masks"] for c in item["pool"][1:3]) for item in items)
        rank1_nfes = sum(item["pool"][0]["remaining_masks"] for item in items)
        method_summaries[method] = {
            "question_count": n,
            "coverage_counts": {str(k): size_counts.get(k, 0) for k in range(1, max_k + 1)},
            "coverage_ge_3_count": sum(1 for item in items if item["pool_size"] >= 3),
            "coverage_3_pct": 100.0 * size_counts.get(3, 0) / n if n else 0.0,
            "coverage_4_pct": 100.0 * size_counts.get(4, 0) / n if n else 0.0,
            "coverage_5_pct": 100.0 * size_counts.get(5, 0) / n if n else 0.0,
            "mean_pool_size": sum(item["pool_size"] for item in items) / n if n else 0.0,
            "reusable_rank1_count": reusable,
            "recorded_e1_accuracy_percent": 100.0 * recorded_correct / n if n else 0.0,
            "rank1_reproduction_checked": len(e1_exact_matches),
            "rank1_reproduction_matched": sum(1 for x in e1_exact_matches if x),
            "projected_rank1_nfes": rank1_nfes,
            "projected_additional_nfes_at_3": additional_nfes_3,
            "projected_additional_nfes_at_le5": additional_nfes_le5,
        }

    # Matched cohorts across methods when >= 2 methods are present
    methods_present = sorted(by_method.keys())
    matched_all_ids: List[str] = []
    matched_ge3_ids: List[str] = []
    if len(methods_present) >= 2:
        id_sets = [{item["example_id"] for item in by_method[m]} for m in methods_present]
        ge3_sets = [{item["example_id"] for item in by_method[m] if item["pool_size"] >= 3} for m in methods_present]
        order = [item["example_id"] for item in extracted_records]
        seen_all, seen_ge3 = set(), set()
        for ex_id in order:
            if ex_id not in seen_all and all(ex_id in s for s in id_sets):
                seen_all.add(ex_id)
                matched_all_ids.append(ex_id)
            if ex_id not in seen_ge3 and all(ex_id in s for s in ge3_sets):
                seen_ge3.add(ex_id)
                matched_ge3_ids.append(ex_id)

    return {
        "records": extracted_records,
        "by_method": method_summaries,
        "matched_all_count": len(matched_all_ids),
        "matched_ge3_count": len(matched_ge3_ids),
        "matched_all_ids": matched_all_ids,
        "matched_ge3_ids": matched_ge3_ids,
    }


@torch.inference_mode()
def complete_oracle_candidates_batch(
    wrapper,
    pending_requests: Sequence[Dict[str, Any]],
    ctx: Dict[str, Any],
    *,
    batch_size: int = 4,
    completion_cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Dict[str, int]]:
    """Complete uncached candidate states with VRAM-bounded deterministic confidence decoding (T=0)."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

    results_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    unique_uncached: List[Dict[str, Any]] = []
    seen_in_batch: Dict[Tuple[str, str], Dict[str, Any]] = {}
    cache_hits = 0

    for req in pending_requests:
        ex_id = req["example_id"]
        s_hash = req["state_hash"]
        cache_key = (ex_id, s_hash)
        if completion_cache is not None and cache_key in completion_cache:
            results_by_key[cache_key] = {**completion_cache[cache_key], "was_cached": True, "completion_wall_seconds": 0.0}
            cache_hits += 1
        elif cache_key in seen_in_batch:
            continue
        else:
            state_tensor = torch.tensor([req["state"]], dtype=torch.long)
            entry = {
                "cache_key": cache_key,
                "example_id": ex_id,
                "prompt_len": int(req["prompt_len"]),
                "initial_state_cpu": state_tensor,
                "reference_solution": req["reference_solution"],
                "remaining_masks": int((state_tensor[0, int(req["prompt_len"]):] == wrapper.mask_id).sum().item()),
            }
            seen_in_batch[cache_key] = entry
            unique_uncached.append(entry)

    # Group by remaining mask count so sequences inside each GPU batch finish together.
    unique_uncached.sort(key=lambda e: (e["remaining_masks"], e["prompt_len"], e["example_id"]))

    device = medal.model_device(wrapper.model)
    pad_token_id = int(ctx["pad_token_id"])
    mask_id = int(wrapper.mask_id)
    termination_ids = ctx["termination"]["token_ids"]
    batched_gpu_forwards = 0
    executed_seq_nfes = 0

    for start in range(0, len(unique_uncached), batch_size):
        chunk = unique_uncached[start : start + batch_size]
        states = [entry["initial_state_cpu"].to(device).clone() for entry in chunk]
        calls = [0] * len(chunk)
        completion_times: List[Optional[float]] = [None] * len(chunk)

        sync(wrapper.model)
        t0 = perf_counter()

        while True:
            active = [
                idx for idx, entry in enumerate(chunk)
                if (states[idx][0, entry["prompt_len"]:] == mask_id).any()
            ]
            if not active:
                break
            current_states = [states[idx] for idx in active]
            ids, attention, _ = pack_states(current_states, pad_token_id, device)
            prediction = wrapper.model(ids) if len(active) == 1 else wrapper.model(ids, attention_mask=attention)
            batched_gpu_forwards += 1
            executed_seq_nfes += len(active)

            for row, idx in enumerate(active):
                entry = chunk[idx]
                state = states[idx]
                prompt_len = entry["prompt_len"]
                calls[idx] += 1
                positions = torch.nonzero(state[0, prompt_len:] == mask_id, as_tuple=False).flatten() + prompt_len
                commit_from_logits(
                    state,
                    prediction.logits[row, :state.shape[1]],
                    prompt_len,
                    mask_id,
                    positions,
                    1,
                    selection_rule="token_probability",
                    temperature=0.0,
                )
                if not (state[0, prompt_len:] == mask_id).any() and completion_times[idx] is None:
                    sync(wrapper.model)
                    completion_times[idx] = perf_counter() - t0

            del prediction, ids, attention, current_states

        sync(wrapper.model)
        total_chunk_time = perf_counter() - t0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for idx, entry in enumerate(chunk):
            final_cpu = states[idx].detach().cpu()
            init_cpu = entry["initial_state_cpu"]
            prompt_len = entry["prompt_len"]
            fixed = init_cpu != mask_id
            fixed[:, :prompt_len] = True
            if not torch.equal(final_cpu[fixed], init_cpu[fixed]):
                raise RuntimeError("Completion altered prompt tokens or MCTS commitments.")
            if (final_cpu[:, prompt_len:] == mask_id).any():
                raise RuntimeError("Completion left masked output positions.")
            if calls[idx] != entry["remaining_masks"]:
                raise RuntimeError(
                    f"Completion NFE mismatch: expected {entry['remaining_masks']} forwards, got {calls[idx]}."
                )

            comp_time = completion_times[idx] if completion_times[idx] is not None else total_chunk_time
            decoded = decode_output(wrapper.tokenizer, final_cpu[0, prompt_len:].tolist(), termination_ids)
            score = score_answer(decoded["scoring_text"], entry["reference_solution"])
            record = {
                "token_ids": final_cpu[0].tolist(),
                "scoring_text": decoded["scoring_text"],
                "raw_output": decoded["raw_output"],
                "score": score,
                "completion_nfes": calls[idx],
                "completion_wall_seconds": comp_time,
                "was_cached": False,
            }
            if completion_cache is not None:
                completion_cache[entry["cache_key"]] = record
            results_by_key[entry["cache_key"]] = record

    stats = {
        "unique_uncached_completed": len(unique_uncached),
        "cache_hits": cache_hits,
        "executed_seq_nfes": executed_seq_nfes,
        "batched_gpu_forwards": batched_gpu_forwards,
    }
    return results_by_key, stats


def majority_vote_candidates(
    candidates: Sequence[Dict[str, Any]],
    reference_solution: Optional[str] = None,
) -> Dict[str, Any]:
    """Select the most frequent valid normalized answer; break ties by completion order.

    Rules:
      - Exclude parsing failures (`predicted_answer is None` or `parse_success is False`).
      - Vote on normalized numerical strings (`extract_answer`).
      - Select highest vote count; resolve ties deterministically by earliest
        first occurrence in candidate/completion order (`Counter` insertion order).
      - Mark all-unparsed questions incorrect without consulting reference answers
        during selection.
    """
    valid = [
        c for c in candidates
        if c.get("parse_success", True) and c.get("predicted_answer") is not None
    ]
    if not valid:
        return {
            "predicted_answer": None,
            "parse_success": False,
            "exact_match": False,
            "winner_votes": 0,
            "valid_votes": 0,
            "tie_broken": False,
            "winner_node_id": None,
            "winner_completion_index": None,
            "vote_counts": {},
        }
    votes = Counter(c["predicted_answer"] for c in valid)
    top_count = max(votes.values())
    tied = [ans for ans, cnt in votes.items() if cnt == top_count]
    winning_answer = tied[0]
    winner_cand = next(c for c in valid if c["predicted_answer"] == winning_answer)
    ref_ans = score_answer("", reference_solution)["reference_answer"] if reference_solution is not None else None
    return {
        "predicted_answer": winning_answer,
        "parse_success": True,
        "exact_match": (winning_answer == ref_ans) if ref_ans is not None else None,
        "winner_votes": top_count,
        "valid_votes": len(valid),
        "tie_broken": len(tied) > 1,
        "winner_node_id": winner_cand.get("node_id"),
        "winner_completion_index": winner_cand.get("completion_index"),
        "vote_counts": dict(votes),
    }


def _majority_vote_outcome(candidates: Sequence[Dict[str, Any]], reference_solution: str) -> Dict[str, Any]:
    """Pick the most frequent extracted answer; break frequency ties by highest reward rank."""
    return majority_vote_candidates(candidates, reference_solution)


def _within_question_pairwise_acc(
    candidates: Sequence[Dict[str, Any]],
    score_key: str,
) -> Optional[float]:
    """Compute P(score(correct) > score(incorrect)) with 0.5 tie weight on mixed questions."""
    correct_vals = [c[score_key] for c in candidates if c["exact_match"] and c.get(score_key) is not None]
    incorrect_vals = [c[score_key] for c in candidates if not c["exact_match"] and c.get(score_key) is not None]
    if not correct_vals or not incorrect_vals:
        return None
    wins = 0.0
    total_pairs = len(correct_vals) * len(incorrect_vals)
    for pos in correct_vals:
        for neg in incorrect_vals:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / total_pairs


def evaluate_question_oracle_strategies(
    pool_info: Dict[str, Any],
    completed_pool: Sequence[Dict[str, Any]],
    *,
    max_k: int = DEFAULT_MAX_K,
) -> Dict[str, Any]:
    """Evaluate Oracle@1, Oracle@3, Oracle@<=5, Random, Majority Vote, Pairwise Rank & NFEs."""
    if not completed_pool:
        raise ValueError("Cannot evaluate strategies on an empty candidate pool.")
    ordered = sorted(completed_pool, key=lambda c: c["reward_rank"])
    top3 = ordered[:3]
    topk = ordered[:max_k]

    rank1 = ordered[0]
    oracle_at_1 = bool(rank1["exact_match"])
    oracle_at_3 = any(bool(c["exact_match"]) for c in top3)
    oracle_at_le5 = any(bool(c["exact_match"]) for c in topk)

    random_expected = sum(1.0 for c in topk if c["exact_match"]) / len(topk)
    random_expected_at_3 = sum(1.0 for c in top3 if c["exact_match"]) / len(top3)
    rng = random.Random(pool_info["seed"])
    random_draw = topk[rng.randrange(len(topk))]

    maj_le5 = _majority_vote_outcome(topk, pool_info["reference_solution"])
    maj_3 = _majority_vote_outcome(top3, pool_info["reference_solution"])

    if oracle_at_1:
        bucket = "rank1_correct"
    elif oracle_at_3:
        bucket = "recoverable_top3"
    elif oracle_at_le5:
        bucket = "recoverable_4_to_5"
    else:
        bucket = "missed_in_pool"

    per_cand_nfes = [int(c["completion_nfes"]) for c in topk]
    rank1_nfes = per_cand_nfes[0]
    add_nfes_3 = sum(per_cand_nfes[1:3])
    add_nfes_le5 = sum(per_cand_nfes[1:])
    total_comp_3 = sum(per_cand_nfes[:3])
    total_comp_le5 = sum(per_cand_nfes)
    search_nfes = int(pool_info["search_budget"]) if pool_info.get("search_nfes") is None else int(pool_info["search_nfes"])

    actual_new_nfes = sum(
        0 if c.get("reused_saved_completion") or c.get("was_cached") else int(c["completion_nfes"])
        for c in topk
    )

    pairwise_q = _within_question_pairwise_acc(topk, "mean_reward")
    pairwise_ig = _within_question_pairwise_acc(topk, "immediate_reward")

    first_correct_rank = next((int(c["reward_rank"]) for c in topk if c["exact_match"]), None)

    return {
        "example_id": pool_info["example_id"],
        "row_id": pool_info["row_id"],
        "seed": pool_info["seed"],
        "method": pool_info["method"],
        "search_budget": pool_info["search_budget"],
        "reward_mode": pool_info.get("reward_mode", "normalized_ig"),
        "selected_depth": pool_info["selected_depth"],
        "max_depth_reached": pool_info["max_depth_reached"],
        "total_distinct_at_d_star": pool_info["total_distinct_at_d_star"],
        "pool_size": len(topk),
        "reference_answer": pool_info["reference_answer"],
        "recorded_e1_exact_match": pool_info["recorded_e1_exact_match"],
        "recorded_e1_predicted_answer": pool_info["recorded_e1_predicted_answer"],
        "rank1_predicted_answer": rank1["predicted_answer"],
        "rank1_parse_success": bool(rank1["parse_success"]),
        "rank1_reused_saved_completion": bool(rank1.get("reused_saved_completion", False)),
        "rank1_matches_original_e1_exact_match": (
            bool(rank1["exact_match"]) == bool(pool_info["recorded_e1_exact_match"])
            if pool_info["recorded_e1_exact_match"] is not None else None
        ),
        "rank1_matches_original_e1_answer": (
            rank1["predicted_answer"] == pool_info["recorded_e1_predicted_answer"]
            if pool_info["recorded_e1_exact_match"] is not None else None
        ),
        "oracle_at_1": oracle_at_1,
        "oracle_at_3": oracle_at_3,
        "oracle_at_le5": oracle_at_le5,
        "random_expected": random_expected,
        "random_expected_at_3": random_expected_at_3,
        "random_seeded_exact_match": bool(random_draw["exact_match"]),
        "random_seeded_node_id": int(random_draw["node_id"]),
        "majority_at_3_exact_match": bool(maj_3["exact_match"]),
        "majority_at_3_predicted_answer": maj_3["predicted_answer"],
        "majority_at_3_parse_success": bool(maj_3["parse_success"]),
        "majority_at_le5_exact_match": bool(maj_le5["exact_match"]),
        "majority_at_le5_predicted_answer": maj_le5["predicted_answer"],
        "majority_at_le5_parse_success": bool(maj_le5["parse_success"]),
        "majority_at_le5_winner_votes": int(maj_le5["winner_votes"]),
        "majority_at_le5_valid_votes": int(maj_le5["valid_votes"]),
        "majority_at_le5_tie_broken": bool(maj_le5["tie_broken"]),
        "gap_at_3": float(oracle_at_3) - float(oracle_at_1),
        "gap_at_le5": float(oracle_at_le5) - float(oracle_at_1),
        "gain_3_to_le5": float(oracle_at_le5) - float(oracle_at_3),
        "recoverability_bucket": bucket,
        "correct_count_in_pool": sum(1 for c in topk if c["exact_match"]),
        "parsed_count_in_pool": sum(1 for c in topk if c["parse_success"]),
        "first_correct_reward_rank": first_correct_rank,
        "is_mixed_pool": pairwise_q is not None,
        "within_question_pairwise_q_acc": pairwise_q,
        "within_question_pairwise_ig_acc": pairwise_ig,
        "search_nfes": search_nfes,
        "rank1_completion_nfes": rank1_nfes,
        "additional_completion_nfes_at_3": add_nfes_3,
        "additional_completion_nfes_at_le5": add_nfes_le5,
        "total_completion_nfes_at_3": total_comp_3,
        "total_completion_nfes_at_le5": total_comp_le5,
        "total_nfes_at_1": search_nfes + rank1_nfes,
        "total_nfes_at_3": search_nfes + total_comp_3,
        "total_nfes_at_le5": search_nfes + total_comp_le5,
        "actual_new_completion_nfes": actual_new_nfes,
    }


def _question_artifact_valid(
    q_out_dir: Path,
    pool_info: Dict[str, Any],
    *,
    max_k: int,
    min_c: int,
) -> Optional[Dict[str, Any]]:
    """Return saved `oracle_candidates.json` if `complete.json` matches current pool identity."""
    marker_file = q_out_dir / "complete.json"
    data_file = q_out_dir / "oracle_candidates.json"
    if not (marker_file.is_file() and data_file.is_file()):
        return None
    try:
        marker = json.loads(marker_file.read_text())
        expected_hashes = [c["state_hash"] for c in pool_info["pool"]]
        if (
            marker.get("version") != ORACLE_ARTIFACT_VERSION
            or marker.get("method") != pool_info["method"]
            or marker.get("example_id") != pool_info["example_id"]
            or marker.get("budget") != pool_info["search_budget"]
            or marker.get("max_k") != max_k
            or marker.get("min_c") != min_c
            or marker.get("pool_state_hashes") != expected_hashes
        ):
            return None
        saved = json.loads(data_file.read_text())
        if len(saved.get("candidates", [])) != len(expected_hashes):
            return None
        return saved
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _build_completed_candidate_record(
    cand: Dict[str, Any],
    comp_result: Dict[str, Any],
    *,
    reused_saved_completion: bool,
) -> Dict[str, Any]:
    score = comp_result["score"]
    return {
        "reward_rank": cand["reward_rank"],
        "node_id": cand["node_id"],
        "depth": cand["depth"],
        "state_hash": cand["state_hash"],
        "visits": cand["visits"],
        "mean_reward": cand["mean_reward"],
        "immediate_reward": cand["immediate_reward"],
        "evaluation_order": cand["evaluation_order"],
        "action": cand["action"],
        "is_selected": cand["is_selected"],
        "is_shortlist": cand["is_shortlist"],
        "remaining_masks": cand["remaining_masks"],
        "completion_nfes": int(comp_result["completion_nfes"]),
        "completion_wall_seconds": float(comp_result.get("completion_wall_seconds", 0.0)),
        "reused_saved_completion": reused_saved_completion,
        "was_cached": bool(comp_result.get("was_cached", False)),
        "scoring_text": comp_result["scoring_text"],
        "raw_output": comp_result.get("raw_output", comp_result["scoring_text"]),
        "predicted_answer": score["predicted_answer"],
        "reference_answer": score["reference_answer"],
        "parse_success": bool(score["parse_success"]),
        "exact_match": bool(score["exact_match"]),
        "token_ids": comp_result["token_ids"],
    }


def _mean_ci_bootstrap(
    values: Sequence[float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using question-level percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(arr.mean())
    if n == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[indices].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


def _spearman_and_point_biserial(xs: Sequence[float], ys: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    """Compute Spearman rank correlation (tie-averaged) and point-biserial correlation."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None, None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return None, None

    pb = float(np.corrcoef(x, y)[0, 1])

    def _avg_ranks(vals: np.ndarray) -> np.ndarray:
        order = np.argsort(vals, kind="mergesort")
        sorted_vals = vals[order]
        ranks = np.empty(len(vals), dtype=np.float64)
        i = 0
        while i < len(vals):
            j = i + 1
            while j < len(vals) and sorted_vals[j] == sorted_vals[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks

    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    if np.std(rx) == 0.0 or np.std(ry) == 0.0:
        return None, pb
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return rho, pb


def _binary_strategy_stats(flags: Sequence[bool], label: str, *, strategy_type: str) -> Dict[str, Any]:
    n = len(flags)
    k = sum(1 for f in flags if f)
    acc = (k / n) if n else 0.0
    lo, hi = wilson_interval(k, n) if n else (0.0, 0.0)
    return {
        "strategy": label,
        "strategy_type": strategy_type,
        "ci_method": "wilson_95",
        "sample_count": n,
        "correct_count": k,
        "accuracy": acc,
        "accuracy_percent": 100.0 * acc,
        "ci_95_low": lo,
        "ci_95_high": hi,
        "ci_95_low_percent": 100.0 * lo,
        "ci_95_high_percent": 100.0 * hi,
    }


def _bootstrap_strategy_stats(
    values: Sequence[float],
    label: str,
    *,
    strategy_type: str,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    n = len(values)
    mean_val, lo, hi = _mean_ci_bootstrap(values, n_boot=n_boot, seed=seed)
    return {
        "strategy": label,
        "strategy_type": strategy_type,
        "ci_method": "bootstrap_95",
        "sample_count": n,
        "correct_count": None,
        "accuracy": mean_val,
        "accuracy_percent": 100.0 * mean_val,
        "ci_95_low": lo,
        "ci_95_high": hi,
        "ci_95_low_percent": 100.0 * lo,
        "ci_95_high_percent": 100.0 * hi,
    }


def _paired_within_method_row(
    method: str,
    cohort: str,
    baseline_name: str,
    comparison_name: str,
    comparison_type: str,
    base_vals: Sequence[float],
    comp_vals: Sequence[float],
    *,
    is_binary: bool,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    n = len(base_vals)
    diffs = [float(c) - float(b) for b, c in zip(base_vals, comp_vals)]
    mean_diff, ci_lo, ci_hi = _mean_ci_bootstrap(diffs, n_boot=n_boot, seed=seed)
    base_mean = sum(float(v) for v in base_vals) / n if n else 0.0
    comp_mean = sum(float(v) for v in comp_vals) / n if n else 0.0
    if is_binary:
        comp_only = sum(1 for b, c in zip(base_vals, comp_vals) if bool(c) and not bool(b))
        base_only = sum(1 for b, c in zip(base_vals, comp_vals) if bool(b) and not bool(c))
        p_val = mcnemar_exact_pvalue(comp_only, base_only)
    else:
        comp_only = None
        base_only = None
        p_val = None
    return {
        "method": method,
        "cohort": cohort,
        "baseline_strategy": baseline_name,
        "comparison_strategy": comparison_name,
        "comparison_type": comparison_type,
        "paired_questions": n,
        "baseline_accuracy_percent": 100.0 * base_mean,
        "comparison_accuracy_percent": 100.0 * comp_mean,
        "delta_percent": 100.0 * mean_diff,
        "delta_ci_95_low_percent": 100.0 * ci_lo,
        "delta_ci_95_high_percent": 100.0 * ci_hi,
        "comparison_only_correct": comp_only,
        "baseline_only_correct": base_only,
        "mcnemar_exact_p": p_val,
    }


def _paired_between_methods_row(
    cohort: str,
    metric_key: str,
    metric_label: str,
    metric_role: str,
    medal_rows: Sequence[Dict[str, Any]],
    ab_rows: Sequence[Dict[str, Any]],
    *,
    is_binary: bool,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    m_vals = [float(r[metric_key]) for r in medal_rows]
    ab_vals = [float(r[metric_key]) for r in ab_rows]
    diffs = [ab - m for m, ab in zip(m_vals, ab_vals)]
    mean_diff, ci_lo, ci_hi = _mean_ci_bootstrap(diffs, n_boot=n_boot, seed=seed)
    n = len(diffs)
    m_mean = sum(m_vals) / n if n else 0.0
    ab_mean = sum(ab_vals) / n if n else 0.0
    if is_binary:
        ab_only = sum(1 for m, ab in zip(m_vals, ab_vals) if bool(ab) and not bool(m))
        m_only = sum(1 for m, ab in zip(m_vals, ab_vals) if bool(m) and not bool(ab))
        p_val = mcnemar_exact_pvalue(ab_only, m_only)
    else:
        ab_only = None
        m_only = None
        p_val = None
    return {
        "cohort": cohort,
        "metric": metric_label,
        "metric_role": metric_role,
        "paired_questions": n,
        "medal_accuracy_percent": 100.0 * m_mean,
        "ab_medal_accuracy_percent": 100.0 * ab_mean,
        "delta_ab_minus_medal_percent": 100.0 * mean_diff,
        "delta_ci_95_low_percent": 100.0 * ci_lo,
        "delta_ci_95_high_percent": 100.0 * ci_hi,
        "ab_medal_only_correct": ab_only,
        "medal_only_correct": m_only,
        "mcnemar_exact_p": p_val,
    }


def compute_oracle_summaries(
    question_rows: Sequence[Dict[str, Any]],
    candidate_rows: Sequence[Dict[str, Any]],
    *,
    methods: Sequence[str] = ("medal", "ab_medal"),
    max_k: int = DEFAULT_MAX_K,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Compute all aggregate strategy comparisons, CIs, coverage, rank diagnostics, and NFEs."""
    by_method_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in question_rows:
        by_method_q[row["method"]].append(row)

    by_method_c: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        by_method_c[row["method"]].append(row)

    # Identify matched cohorts when both MEDAL and AB-MEDAL exist
    matched_all_ids: List[str] = []
    matched_ge3_ids: List[str] = []
    if all(m in by_method_q for m in ("medal", "ab_medal")):
        m_map = {r["example_id"]: r for r in by_method_q["medal"]}
        ab_map = {r["example_id"]: r for r in by_method_q["ab_medal"]}
        for r in by_method_q["medal"]:
            ex_id = r["example_id"]
            if ex_id in ab_map:
                matched_all_ids.append(ex_id)
                if r["pool_size"] >= 3 and ab_map[ex_id]["pool_size"] >= 3:
                    matched_ge3_ids.append(ex_id)

    cohorts_for_method: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = {}
    for method in methods:
        rows = by_method_q.get(method, [])
        if not rows:
            continue
        entries = [("all_evaluated", rows)]
        if matched_ge3_ids and len(matched_ge3_ids) != len(rows):
            ge3_set = set(matched_ge3_ids)
            entries.append(("matched_ge3", [r for r in rows if r["example_id"] in ge3_set]))
        elif matched_ge3_ids:
            entries.append(("matched_ge3", rows))
        cohorts_for_method[method] = entries

    method_comparison_rows: List[Dict[str, Any]] = []
    within_method_rows: List[Dict[str, Any]] = []
    coverage_rows: List[Dict[str, Any]] = []
    nfe_rows: List[Dict[str, Any]] = []
    rank1_verification_rows: List[Dict[str, Any]] = []
    recoverability_rows: List[Dict[str, Any]] = []

    for method, cohort_entries in cohorts_for_method.items():
        for cohort_name, rows in cohort_entries:
            n = len(rows)
            if not n:
                continue
            strategies = [
                _binary_strategy_stats([r["oracle_at_1"] for r in rows], "Oracle@1 (Reward-Selected)", strategy_type="deployable"),
                _bootstrap_strategy_stats([r["random_expected"] for r in rows], "Random Selection (Expected)", strategy_type="deployable", n_boot=n_boot, seed=bootstrap_seed),
                _binary_strategy_stats([r["majority_at_3_exact_match"] for r in rows], "Majority Voting (@3)", strategy_type="deployable"),
                _binary_strategy_stats([r["majority_at_le5_exact_match"] for r in rows], "Majority Voting (@<=5)", strategy_type="deployable"),
                _binary_strategy_stats([r["oracle_at_3"] for r in rows], "Oracle@3 (Primary Upper Bound)", strategy_type="diagnostic_oracle"),
                _binary_strategy_stats([r["oracle_at_le5"] for r in rows], "Oracle@<=5 (Secondary Upper Bound)", strategy_type="diagnostic_oracle"),
            ]
            for st in strategies:
                method_comparison_rows.append({"method": method, "cohort": cohort_name, **st})

            # Within-method paired comparisons vs Reward-Selected (Oracle@1)
            r1_flags = [r["oracle_at_1"] for r in rows]
            within_method_rows.extend([
                _paired_within_method_row(
                    method, cohort_name, "Oracle@1 (Reward-Selected)", "Majority Voting (@<=5)",
                    "deployable_vs_deployable", r1_flags, [r["majority_at_le5_exact_match"] for r in rows],
                    is_binary=True, n_boot=n_boot, seed=bootstrap_seed,
                ),
                _paired_within_method_row(
                    method, cohort_name, "Oracle@1 (Reward-Selected)", "Majority Voting (@3)",
                    "deployable_vs_deployable", r1_flags, [r["majority_at_3_exact_match"] for r in rows],
                    is_binary=True, n_boot=n_boot, seed=bootstrap_seed,
                ),
                _paired_within_method_row(
                    method, cohort_name, "Oracle@1 (Reward-Selected)", "Random Selection (Expected)",
                    "deployable_vs_deployable", r1_flags, [r["random_expected"] for r in rows],
                    is_binary=False, n_boot=n_boot, seed=bootstrap_seed,
                ),
                _paired_within_method_row(
                    method, cohort_name, "Oracle@1 (Reward-Selected)", "Oracle@3 (Diagnostic Upper Bound)",
                    "oracle_selection_gap", r1_flags, [r["oracle_at_3"] for r in rows],
                    is_binary=True, n_boot=n_boot, seed=bootstrap_seed,
                ),
                _paired_within_method_row(
                    method, cohort_name, "Oracle@1 (Reward-Selected)", "Oracle@<=5 (Diagnostic Upper Bound)",
                    "oracle_selection_gap", r1_flags, [r["oracle_at_le5"] for r in rows],
                    is_binary=True, n_boot=n_boot, seed=bootstrap_seed,
                ),
                _paired_within_method_row(
                    method, cohort_name, "Oracle@3 (Diagnostic Upper Bound)", "Oracle@<=5 (Diagnostic Upper Bound)",
                    "oracle_depth_expansion", [r["oracle_at_3"] for r in rows], [r["oracle_at_le5"] for r in rows],
                    is_binary=True, n_boot=n_boot, seed=bootstrap_seed,
                ),
            ])

            if cohort_name == "all_evaluated":
                # Candidate coverage
                counts = Counter(r["pool_size"] for r in rows)
                lt3 = sum(cnt for k, cnt in counts.items() if k < 3)
                coverage_rows.append({
                    "method": method,
                    "sample_count": n,
                    "count_lt3": lt3,
                    "count_3": counts.get(3, 0),
                    "count_4": counts.get(4, 0),
                    "count_5": counts.get(5, 0),
                    "pct_lt3": 100.0 * lt3 / n,
                    "pct_3": 100.0 * counts.get(3, 0) / n,
                    "pct_4": 100.0 * counts.get(4, 0) / n,
                    "pct_5": 100.0 * counts.get(5, 0) / n,
                    "pct_ge3": 100.0 * sum(1 for r in rows if r["pool_size"] >= 3) / n,
                    "mean_pool_size": sum(r["pool_size"] for r in rows) / n,
                    "mean_total_distinct_at_d_star": sum(r["total_distinct_at_d_star"] for r in rows) / n,
                })

                # NFE accounting
                nfe_rows.append({
                    "method": method,
                    "sample_count": n,
                    "mean_selected_depth": sum(r["selected_depth"] for r in rows) / n,
                    "mean_search_nfes": sum(r["search_nfes"] for r in rows) / n,
                    "mean_rank1_completion_nfes": sum(r["rank1_completion_nfes"] for r in rows) / n,
                    "mean_additional_completion_nfes_at_3": sum(r["additional_completion_nfes_at_3"] for r in rows) / n,
                    "mean_additional_completion_nfes_at_le5": sum(r["additional_completion_nfes_at_le5"] for r in rows) / n,
                    "mean_total_nfes_at_1": sum(r["total_nfes_at_1"] for r in rows) / n,
                    "mean_total_nfes_at_3": sum(r["total_nfes_at_3"] for r in rows) / n,
                    "mean_total_nfes_at_le5": sum(r["total_nfes_at_le5"] for r in rows) / n,
                    "total_actual_new_completion_nfes": sum(r["actual_new_completion_nfes"] for r in rows),
                    "total_theoretical_additional_nfes_at_le5": sum(r["additional_completion_nfes_at_le5"] for r in rows),
                })

                # Rank-1 reproduction verification
                rec_rows = [r for r in rows if r["recorded_e1_exact_match"] is not None]
                rec_acc = (100.0 * sum(1 for r in rec_rows if r["recorded_e1_exact_match"]) / len(rec_rows)) if rec_rows else None
                rank1_acc = 100.0 * sum(1 for r in rows if r["oracle_at_1"]) / n
                exact_agrees = [r["rank1_matches_original_e1_exact_match"] for r in rows if r["rank1_matches_original_e1_exact_match"] is not None]
                ans_agrees = [r["rank1_matches_original_e1_answer"] for r in rows if r["rank1_matches_original_e1_answer"] is not None]
                rank1_verification_rows.append({
                    "method": method,
                    "sample_count": n,
                    "reused_saved_rank1_count": sum(1 for r in rows if r["rank1_reused_saved_completion"]),
                    "recorded_e1_accuracy_percent": rec_acc,
                    "evaluated_rank1_accuracy_percent": rank1_acc,
                    "accuracy_diff_percent": (rank1_acc - rec_acc) if rec_acc is not None else None,
                    "exact_match_agreement_count": sum(1 for x in exact_agrees if x),
                    "exact_match_checked_count": len(exact_agrees),
                    "answer_agreement_count": sum(1 for x in ans_agrees if x),
                })

                # Recoverability buckets
                b_counts = Counter(r["recoverability_bucket"] for r in rows)
                rec_row: Dict[str, Any] = {"method": method, "sample_count": n}
                for bucket in RECOVERABILITY_BUCKETS:
                    rec_row[f"{bucket}_count"] = b_counts.get(bucket, 0)
                    rec_row[f"{bucket}_pct"] = 100.0 * b_counts.get(bucket, 0) / n
                recoverability_rows.append(rec_row)

    # Between-method comparisons (AB-MEDAL vs MEDAL)
    between_method_rows: List[Dict[str, Any]] = []
    if "medal" in by_method_q and "ab_medal" in by_method_q:
        m_map = {r["example_id"]: r for r in by_method_q["medal"]}
        ab_map = {r["example_id"]: r for r in by_method_q["ab_medal"]}
        for cohort_name, id_list in (("matched_ge3", matched_ge3_ids), ("matched_all", matched_all_ids)):
            if not id_list:
                continue
            m_sub = [m_map[eid] for eid in id_list]
            ab_sub = [ab_map[eid] for eid in id_list]
            specs = [
                ("oracle_at_1", "Oracle@1 (Reward-Selected)", "deployable", True),
                ("random_expected", "Random Selection (Expected)", "deployable", False),
                ("majority_at_3_exact_match", "Majority Voting (@3)", "deployable", True),
                ("majority_at_le5_exact_match", "Majority Voting (@<=5)", "deployable", True),
                ("oracle_at_3", "Oracle@3 (Primary Oracle)", "primary_diagnostic_oracle", True),
                ("oracle_at_le5", "Oracle@<=5 (Secondary Oracle)", "secondary_diagnostic_oracle", True),
            ]
            for key, label, role, is_bin in specs:
                between_method_rows.append(
                    _paired_between_methods_row(
                        cohort_name, key, label, role, m_sub, ab_sub,
                        is_binary=is_bin, n_boot=n_boot, seed=bootstrap_seed,
                    )
                )

    # Reward rank vs correctness & within-question pairwise ranking accuracy
    rank_breakdown_rows: List[Dict[str, Any]] = []
    reward_diagnostics_rows: List[Dict[str, Any]] = []
    for method in methods:
        c_rows = by_method_c.get(method, [])
        q_rows = by_method_q.get(method, [])
        if not c_rows or not q_rows:
            continue
        full5_ids = {r["example_id"] for r in q_rows if r["pool_size"] == max_k}
        for subset_name, subset_c in (("all_available", c_rows), ("full_k5_subset", [c for c in c_rows if c["example_id"] in full5_ids])):
            if not subset_c:
                continue
            for rank in range(1, max_k + 1):
                at_r = [c for c in subset_c if c["reward_rank"] == rank]
                if not at_r:
                    continue
                nr = len(at_r)
                corr = sum(1 for c in at_r if c["exact_match"])
                parsed = sum(1 for c in at_r if c["parse_success"])
                lo, hi = wilson_interval(corr, nr)
                rank_breakdown_rows.append({
                    "method": method,
                    "subset": subset_name,
                    "reward_rank": rank,
                    "sample_count": nr,
                    "correct_count": corr,
                    "accuracy_percent": 100.0 * corr / nr,
                    "ci_95_low_percent": 100.0 * lo,
                    "ci_95_high_percent": 100.0 * hi,
                    "parse_rate_percent": 100.0 * parsed / nr,
                    "mean_q": sum(c["mean_reward"] for c in at_r) / nr,
                    "mean_immediate_ig": (
                        sum(c["immediate_reward"] for c in at_r if c["immediate_reward"] is not None)
                        / max(1, sum(1 for c in at_r if c["immediate_reward"] is not None))
                    ),
                })

        mixed_q = [r for r in q_rows if r["within_question_pairwise_q_acc"] is not None]
        pairwise_q_vals = [r["within_question_pairwise_q_acc"] for r in mixed_q]
        pairwise_ig_vals = [r["within_question_pairwise_ig_acc"] for r in mixed_q if r["within_question_pairwise_ig_acc"] is not None]
        pw_q_mean, pw_q_lo, pw_q_hi = _mean_ci_bootstrap(pairwise_q_vals, n_boot=n_boot, seed=bootstrap_seed)
        pw_ig_mean, pw_ig_lo, pw_ig_hi = _mean_ci_bootstrap(pairwise_ig_vals, n_boot=n_boot, seed=bootstrap_seed)

        mixed_ids = {r["example_id"] for r in mixed_q}
        mixed_pos = [c for c in c_rows if c["example_id"] in mixed_ids and c["exact_match"]]
        mixed_neg = [c for c in c_rows if c["example_id"] in mixed_ids and not c["exact_match"]]
        oracle_hit_rows = [r for r in q_rows if r["oracle_at_le5"]]
        top1_given_oracle = (sum(1 for r in oracle_hit_rows if r["oracle_at_1"]) / len(oracle_hit_rows)) if oracle_hit_rows else 0.0

        rho_q, pb_q = _spearman_and_point_biserial(
            [c["mean_reward"] for c in c_rows],
            [1.0 if c["exact_match"] else 0.0 for c in c_rows],
        )
        rho_rank, pb_rank = _spearman_and_point_biserial(
            [-float(c["reward_rank"]) for c in c_rows],
            [1.0 if c["exact_match"] else 0.0 for c in c_rows],
        )

        reward_diagnostics_rows.append({
            "method": method,
            "total_questions": len(q_rows),
            "total_candidates": len(c_rows),
            "eligible_mixed_questions": len(mixed_q),
            "within_q_pairwise_q_acc": pw_q_mean if mixed_q else None,
            "within_q_pairwise_q_ci_low": pw_q_lo if mixed_q else None,
            "within_q_pairwise_q_ci_high": pw_q_hi if mixed_q else None,
            "within_q_pairwise_ig_acc": pw_ig_mean if pairwise_ig_vals else None,
            "within_q_pairwise_ig_ci_low": pw_ig_lo if pairwise_ig_vals else None,
            "within_q_pairwise_ig_ci_high": pw_ig_hi if pairwise_ig_vals else None,
            "mixed_correct_mean_q": (sum(c["mean_reward"] for c in mixed_pos) / len(mixed_pos)) if mixed_pos else None,
            "mixed_incorrect_mean_q": (sum(c["mean_reward"] for c in mixed_neg) / len(mixed_neg)) if mixed_neg else None,
            "mixed_correct_mean_rank": (sum(c["reward_rank"] for c in mixed_pos) / len(mixed_pos)) if mixed_pos else None,
            "mixed_incorrect_mean_rank": (sum(c["reward_rank"] for c in mixed_neg) / len(mixed_neg)) if mixed_neg else None,
            "top1_hit_given_oracle_le5_pct": 100.0 * top1_given_oracle,
            "pooled_spearman_q_vs_correct": rho_q,
            "pooled_point_biserial_q_vs_correct": pb_q,
            "pooled_spearman_neg_rank_vs_correct": rho_rank,
            "pooled_point_biserial_neg_rank_vs_correct": pb_rank,
        })

    return {
        "method_comparison": method_comparison_rows,
        "within_method_comparisons": within_method_rows,
        "between_method_comparisons": between_method_rows,
        "candidate_coverage": coverage_rows,
        "rank_breakdown": rank_breakdown_rows,
        "reward_diagnostics": reward_diagnostics_rows,
        "nfe_summary": nfe_rows,
        "rank1_verification": rank1_verification_rows,
        "recoverability": recoverability_rows,
        "matched_all_count": len(matched_all_ids),
        "matched_ge3_count": len(matched_ge3_ids),
    }


def _save_fig(fig: plt.Figure, stem: Path) -> Dict[str, Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": png_path, "pdf": pdf_path}


def generate_oracle_figures(
    summary_bundle: Dict[str, Any],
    figures_dir: Path | str,
    *,
    budget: int = DEFAULT_BUDGET,
    max_k: int = DEFAULT_MAX_K,
) -> Dict[str, Dict[str, Path]]:
    """Generate the 4 prioritized publication figures (PNG + PDF)."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    palette = {"medal": "#2b5c8f", "ab_medal": "#d95f02"}
    labels = {"medal": "MEDAL (RIG)", "ab_medal": "AB-MEDAL (RIG)"}
    exported: Dict[str, Dict[str, Path]] = {}

    comp_rows = summary_bundle.get("method_comparison", [])
    methods_present = [m for m in ("medal", "ab_medal") if any(r["method"] == m for r in comp_rows)]
    preferred_cohort = "matched_ge3" if any(r["cohort"] == "matched_ge3" for r in comp_rows) else "all_evaluated"

    # Fig 1 (Essential): Oracle vs. Reward-Selected & Deployable Strategies
    if methods_present:
        strat_order = [
            "Oracle@1 (Reward-Selected)",
            "Random Selection (Expected)",
            "Majority Voting (@3)",
            "Majority Voting (@<=5)",
            "Oracle@3 (Primary Upper Bound)",
            "Oracle@<=5 (Secondary Upper Bound)",
        ]
        short_labels = [
            "Reward\n(Oracle@1)",
            "Random\n(Expected)",
            "Majority\n(@3)",
            "Majority\n(@<=5)",
            "Oracle@3*\n(Primary UB)",
            "Oracle@<=5*\n(Secondary UB)",
        ]
        fig, ax = plt.subplots(figsize=(11, 5.2))
        x = np.arange(len(strat_order))
        width = 0.36 if len(methods_present) == 2 else 0.5

        ax.axvspan(3.5, 5.5, color="#f3f4f6", alpha=0.85, zorder=0)
        ax.axvline(3.5, color="#6b7280", linestyle="--", lw=1.3, zorder=1)

        for m_idx, method in enumerate(methods_present):
            offset = (m_idx - 0.5 * (len(methods_present) - 1)) * width
            sub = {r["strategy"]: r for r in comp_rows if r["method"] == method and r["cohort"] == preferred_cohort}
            heights = [sub.get(s, {}).get("accuracy_percent", 0.0) for s in strat_order]
            err_lo = [max(0.0, h - sub.get(s, {}).get("ci_95_low_percent", h)) for h, s in zip(heights, strat_order)]
            err_hi = [max(0.0, sub.get(s, {}).get("ci_95_high_percent", h) - h) for h, s in zip(heights, strat_order)]

            for i, s in enumerate(strat_order):
                is_oracle = i >= 4
                bars = ax.bar(
                    x[i] + offset,
                    heights[i],
                    width,
                    color=palette[method],
                    alpha=0.55 if is_oracle else 0.92,
                    hatch="//" if is_oracle else None,
                    edgecolor="#1f2937" if is_oracle else palette[method],
                    linewidth=1.0,
                    label=labels[method] if i == 0 else None,
                    zorder=3,
                )
                ax.errorbar(
                    x[i] + offset, heights[i],
                    yerr=[[err_lo[i]], [err_hi[i]]],
                    fmt="none", ecolor="#111827", elinewidth=1.1, capsize=3, zorder=4,
                )
                ax.text(
                    x[i] + offset, heights[i] + err_hi[i] + 1.4,
                    f"{heights[i]:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold",
                )

        ax.text(1.5, 97, "Deployable Selection Strategies", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#111827")
        ax.text(4.5, 97, "*Diagnostic Upper Bounds\n(Not Deployable)", ha="center", va="top", fontsize=9, fontweight="bold", color="#374151")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=9)
        ax.set_ylabel("GSM8K Accuracy (%)", fontsize=10.5)
        ax.set_ylim(0, 104)
        cohort_note = "Matched >=3 Candidates" if preferred_cohort == "matched_ge3" else "All Evaluated"
        ax.set_title(f"Fig 1: Candidate Selection vs. Oracle@K Upper Bounds (B={budget}, RIG, {cohort_note})", fontsize=12, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4, zorder=0)
        ax.legend(loc="upper left", frameon=True)
        fig.tight_layout()
        exported["fig1_oracle_vs_reward_accuracy"] = _save_fig(fig, out_dir / "fig1_oracle_vs_reward_accuracy")

    # Fig 2 (Essential): Recoverability Breakdown
    rec_rows = summary_bundle.get("recoverability", [])
    if rec_rows:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        bucket_specs = [
            ("rank1_correct", "Rank-1 Correct (Oracle@1)", "#1b7837"),
            ("recoverable_top3", "Recoverable in Ranks 2-3", "#7fbf7b"),
            ("recoverable_4_to_5", "Recoverable in Ranks 4-5", "#fdae61"),
            ("missed_in_pool", "Missed in Top-5 Pool", "#d73027"),
        ]
        m_order = [r["method"] for r in rec_rows]
        x = np.arange(len(m_order))
        bottoms = np.zeros(len(m_order))
        for b_key, b_label, b_color in bucket_specs:
            vals = np.array([r[f"{b_key}_pct"] for r in rec_rows])
            cnts = [r[f"{b_key}_count"] for r in rec_rows]
            ax.bar(x, vals, width=0.5, bottom=bottoms, label=b_label, color=b_color, edgecolor="white", linewidth=0.8)
            for idx, (val, cnt) in enumerate(zip(vals, cnts)):
                if val >= 5.0:
                    ax.text(
                        x[idx], bottoms[idx] + val / 2.0,
                        f"{val:.1f}%\n(n={cnt})", ha="center", va="center",
                        fontsize=8.5, fontweight="bold",
                        color="white" if b_key in ("rank1_correct", "missed_in_pool") else "#111827",
                    )
            bottoms += vals
        ax.set_xticks(x)
        ax.set_xticklabels([labels.get(m, m.upper()) for m in m_order], fontsize=10, fontweight="bold")
        ax.set_ylabel("Share of Questions (%)", fontsize=10.5)
        ax.set_ylim(0, 105)
        ax.set_title(f"Fig 2: Question Recoverability Breakdown Across Top-{max_k} Candidates (B={budget}, RIG)", fontsize=11.5, fontweight="bold")
        ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        exported["fig2_recoverability_breakdown"] = _save_fig(fig, out_dir / "fig2_recoverability_breakdown")

    # Fig 3 (Essential): Reward Rank vs. Correctness + Within-Question Pairwise Ranking Accuracy
    rank_rows = summary_bundle.get("rank_breakdown", [])
    diag_rows = summary_bundle.get("reward_diagnostics", [])
    if rank_rows:
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
        for method in methods_present:
            sub = sorted([r for r in rank_rows if r["method"] == method and r["subset"] == "all_available"], key=lambda r: r["reward_rank"])
            if not sub:
                continue
            ranks = [r["reward_rank"] for r in sub]
            accs = [r["accuracy_percent"] for r in sub]
            parses = [r["parse_rate_percent"] for r in sub]
            ax_l.plot(ranks, accs, marker="o", lw=2.2, color=palette[method], label=f"{labels[method]} Accuracy")
            ax_l.plot(ranks, parses, marker="s", lw=1.4, linestyle=":", color=palette[method], alpha=0.7, label=f"{labels[method]} Parse Rate")
        ax_l.set_xticks(list(range(1, max_k + 1)))
        ax_l.set_xlabel("Candidate Reward Rank (1 = Highest Q_R)", fontsize=10)
        ax_l.set_ylabel("Rate (%)", fontsize=10)
        ax_l.set_ylim(0, 105)
        ax_l.set_title("Accuracy & Parse Rate by Reward Rank", fontsize=11, fontweight="bold")
        ax_l.grid(True, linestyle="--", alpha=0.45)
        ax_l.legend(fontsize=8.5, frameon=True)

        # Right panel: Within-question pairwise ranking accuracy P(Q_R(correct) > Q_R(incorrect))
        d_map = {r["method"]: r for r in diag_rows}
        x_m = np.arange(len(methods_present))
        ax_r.axhline(50.0, color="#6b7280", linestyle="--", lw=1.3, label="Random Ranking (50%)")
        for idx, method in enumerate(methods_present):
            d = d_map.get(method, {})
            pw = d.get("within_q_pairwise_q_acc")
            if pw is not None:
                val = 100.0 * pw
                lo = 100.0 * d.get("within_q_pairwise_q_ci_low", pw)
                hi = 100.0 * d.get("within_q_pairwise_q_ci_high", pw)
                ax_r.bar(idx, val, width=0.48, color=palette[method], alpha=0.9)
                ax_r.errorbar(idx, val, yerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]], fmt="none", ecolor="#111827", capsize=4, lw=1.2)
                n_mix = d.get("eligible_mixed_questions", 0)
                ax_r.text(idx, val + max(0.0, hi - val) + 2.0, f"{val:.1f}%\n(mixed n={n_mix})", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax_r.set_xticks(x_m)
        ax_r.set_xticklabels([labels.get(m, m.upper()) for m in methods_present], fontsize=9.5, fontweight="bold")
        ax_r.set_ylabel("Pairwise Ranking Acc P(Q+ > Q-) (%)", fontsize=10)
        ax_r.set_ylim(0, 108)
        ax_r.set_title("Within-Question Pairwise Reward Ranking", fontsize=11, fontweight="bold")
        ax_r.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax_r.legend(loc="lower right", fontsize=8.5, frameon=True)

        fig.suptitle(f"Fig 3: Reward Rank Calibration vs. Candidate Correctness (B={budget}, RIG)", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        exported["fig3_reward_rank_vs_correctness"] = _save_fig(fig, out_dir / "fig3_reward_rank_vs_correctness")

    # Fig 4 (Useful): Accuracy vs. Total NFEs (distinguishing deployable vs oracle)
    nfe_map = {r["method"]: r for r in summary_bundle.get("nfe_summary", [])}
    if nfe_map and comp_rows:
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        for method in methods_present:
            nfe = nfe_map.get(method)
            if not nfe:
                continue
            sub = {r["strategy"]: r for r in comp_rows if r["method"] == method and r["cohort"] == "all_evaluated"}
            if not sub:
                continue
            dep_pts = [
                (nfe["mean_total_nfes_at_1"], sub["Oracle@1 (Reward-Selected)"]["accuracy_percent"], "Reward-Selected"),
                (nfe["mean_total_nfes_at_3"], sub["Majority Voting (@3)"]["accuracy_percent"], "Majority@3"),
                (nfe["mean_total_nfes_at_le5"], sub["Majority Voting (@<=5)"]["accuracy_percent"], "Majority@<=5"),
            ]
            ora_pts = [
                (nfe["mean_total_nfes_at_1"], sub["Oracle@1 (Reward-Selected)"]["accuracy_percent"], "Oracle@1"),
                (nfe["mean_total_nfes_at_3"], sub["Oracle@3 (Primary Upper Bound)"]["accuracy_percent"], "Oracle@3*"),
                (nfe["mean_total_nfes_at_le5"], sub["Oracle@<=5 (Secondary Upper Bound)"]["accuracy_percent"], "Oracle@<=5*"),
            ]
            ax.plot(
                [p[0] for p in dep_pts], [p[1] for p in dep_pts],
                marker="o", lw=2.2, color=palette[method],
                label=f"{labels[method]} (Deployable)",
            )
            ax.plot(
                [p[0] for p in ora_pts], [p[1] for p in ora_pts],
                marker="^", markersize=7, markerfacecolor="white", markeredgewidth=1.8,
                lw=1.8, linestyle="--", color=palette[method],
                label=f"{labels[method]} (*Oracle Upper Bound)",
            )
            for x_v, y_v, txt in dep_pts[1:]:
                ax.annotate(txt, (x_v, y_v), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8, color=palette[method])
            for x_v, y_v, txt in ora_pts[1:]:
                ax.annotate(txt, (x_v, y_v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=palette[method])
        ax.set_xlabel("Mean Total NFEs (Search B=256 + Candidate Completions)", fontsize=10)
        ax.set_ylabel("GSM8K Accuracy (%)", fontsize=10)
        ax.set_title(f"Fig 4: Accuracy vs. Total NFEs — Deployable vs. *Oracle Upper Bounds (B={budget}, RIG)", fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.5, frameon=True)
        fig.tight_layout()
        exported["fig4_accuracy_vs_nfes"] = _save_fig(fig, out_dir / "fig4_accuracy_vs_nfes")

    return exported


def run_oracle_evaluation(
    wrapper,
    checkpoint_records: Sequence[Dict[str, Any]],
    ctx: Dict[str, Any],
    output_dir: Path | str,
    *,
    max_k: int = DEFAULT_MAX_K,
    min_c: int = DEFAULT_MIN_C,
    batch_size: int = 4,
    reuse_saved_rank1: bool = True,
    resume: bool = True,
    completion_cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Run resumable Oracle@K evaluation across saved E1 checkpoints without altering inputs."""
    out_root = Path(output_dir)
    summaries_dir = out_root / "summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    if completion_cache is None:
        completion_cache = {}

    if "termination" not in ctx or "pad_token_id" not in ctx:
        termination = resolve_termination_tokens(wrapper.tokenizer, wrapper.model, wrapper.mask_id)
        pad = getattr(wrapper.tokenizer, "pad_token_id", None) or termination["eos_token_id"]
        ctx["termination"] = termination
        ctx["pad_token_id"] = pad

    gen_length = int(ctx.get("common", {}).get("generation", {}).get("gen_length", DEFAULT_GEN_LENGTH))
    extracted_pools = [
        extract_oracle_candidate_pool(
            rec["checkpoint_dir"], max_k=max_k, min_c=min_c, gen_length=gen_length, mask_id=wrapper.mask_id
        )
        for rec in checkpoint_records
    ]

    # Seed completion cache with already-valid saved Rank-1 completions if reuse enabled
    if reuse_saved_rank1:
        for pool_info in extracted_pools:
            saved = pool_info["saved_rank1_completion"]
            if saved is not None:
                r1 = pool_info["pool"][0]
                completion_cache.setdefault((pool_info["example_id"], r1["state_hash"]), {**saved, "was_cached": True})

    question_rows: List[Dict[str, Any]] = []
    candidate_rows: List[Dict[str, Any]] = []
    execution_stats = {"reused_rank1": 0, "newly_completed_candidates": 0, "cache_hits": 0, "executed_seq_nfes": 0, "batched_gpu_forwards": 0, "resumed_questions": 0}

    for idx, pool_info in enumerate(extracted_pools, start=1):
        method = pool_info["method"]
        ex_id = pool_info["example_id"]
        q_out_dir = out_root / method / ex_id
        q_out_dir.mkdir(parents=True, exist_ok=True)

        saved_q = _question_artifact_valid(q_out_dir, pool_info, max_k=max_k, min_c=min_c) if resume else None
        if saved_q is not None:
            completed_pool = saved_q["candidates"]
            q_row = saved_q["question_metrics"]
            execution_stats["resumed_questions"] += 1
            for c in completed_pool:
                completion_cache.setdefault(
                    (ex_id, c["state_hash"]),
                    {
                        "token_ids": c["token_ids"],
                        "scoring_text": c["scoring_text"],
                        "raw_output": c.get("raw_output", c["scoring_text"]),
                        "score": {
                            "predicted_answer": c["predicted_answer"],
                            "reference_answer": c["reference_answer"],
                            "parse_success": c["parse_success"],
                            "exact_match": c["exact_match"],
                        },
                        "completion_nfes": c["completion_nfes"],
                        "completion_wall_seconds": c.get("completion_wall_seconds", 0.0),
                        "was_cached": True,
                    },
                )
        else:
            (q_out_dir / "complete.json").unlink(missing_ok=True)
            pending_reqs = []
            rank1_reused_obj = pool_info["saved_rank1_completion"] if reuse_saved_rank1 else None

            for cand in pool_info["pool"]:
                if cand["reward_rank"] == 1 and rank1_reused_obj is not None:
                    continue
                pending_reqs.append({
                    "example_id": ex_id,
                    "method": method,
                    "reward_rank": cand["reward_rank"],
                    "node_id": cand["node_id"],
                    "state": cand["state"],
                    "state_hash": cand["state_hash"],
                    "prompt_len": pool_info["prompt_len"],
                    "reference_solution": pool_info["reference_solution"],
                })

            batch_res, batch_stats = complete_oracle_candidates_batch(
                wrapper, pending_reqs, ctx, batch_size=batch_size, completion_cache=completion_cache
            )
            execution_stats["newly_completed_candidates"] += batch_stats["unique_uncached_completed"]
            execution_stats["cache_hits"] += batch_stats["cache_hits"]
            execution_stats["executed_seq_nfes"] += batch_stats["executed_seq_nfes"]
            execution_stats["batched_gpu_forwards"] += batch_stats["batched_gpu_forwards"]

            completed_pool = []
            for cand in pool_info["pool"]:
                if cand["reward_rank"] == 1 and rank1_reused_obj is not None:
                    execution_stats["reused_rank1"] += 1
                    comp_obj = {**rank1_reused_obj, "was_cached": False}
                    completed_pool.append(_build_completed_candidate_record(cand, comp_obj, reused_saved_completion=True))
                else:
                    comp_obj = batch_res[(ex_id, cand["state_hash"])]
                    completed_pool.append(_build_completed_candidate_record(cand, comp_obj, reused_saved_completion=False))

            q_row = evaluate_question_oracle_strategies(pool_info, completed_pool, max_k=max_k)
            save_json(q_out_dir / "oracle_candidates.json", {
                "version": ORACLE_ARTIFACT_VERSION,
                "source_checkpoint_dir": pool_info["source_checkpoint_dir"],
                "question_metrics": q_row,
                "candidates": completed_pool,
            })
            save_json(q_out_dir / "complete.json", {
                "version": ORACLE_ARTIFACT_VERSION,
                "method": method,
                "example_id": ex_id,
                "budget": pool_info["search_budget"],
                "max_k": max_k,
                "min_c": min_c,
                "pool_state_hashes": [c["state_hash"] for c in pool_info["pool"]],
            })

        question_rows.append(q_row)
        for c in completed_pool:
            candidate_rows.append({
                "example_id": ex_id,
                "row_id": pool_info["row_id"],
                "method": method,
                "search_budget": pool_info["search_budget"],
                "selected_depth": pool_info["selected_depth"],
                "pool_size": pool_info["pool_size"],
                **{k: v for k, v in c.items() if k not in ("token_ids", "action")},
                "action": json.dumps(c["action"]) if c["action"] is not None else None,
            })

        status_sym = "✓" if q_row["oracle_at_1"] else ("★" if q_row["oracle_at_le5"] else "✗")
        print(
            f"  [{idx}/{len(extracted_pools)} {status_sym}] {method.upper():8s} {ex_id:<10} | "
            f"Pool={q_row['pool_size']} d*={q_row['selected_depth']:2d} | "
            f"O@1={int(q_row['oracle_at_1'])} O@3={int(q_row['oracle_at_3'])} O@<=5={int(q_row['oracle_at_le5'])} "
            f"Maj={int(q_row['majority_at_le5_exact_match'])} Rand={q_row['random_expected']:.2f} | "
            f"NewNFEs={q_row['actual_new_completion_nfes']}",
            flush=True,
        )
        # Incremental CSV flush so partial Colab sessions keep queryable progress.
        write_csv(summaries_dir / "oracle_per_question.csv", question_rows)
        write_csv(summaries_dir / "oracle_per_candidate.csv", candidate_rows)

    methods_present = tuple(m for m in ("medal", "ab_medal") if any(r["method"] == m for r in question_rows))
    if not methods_present:
        methods_present = tuple(sorted({r["method"] for r in question_rows}))

    summary_bundle = compute_oracle_summaries(
        question_rows, candidate_rows, methods=methods_present, max_k=max_k,
        n_boot=n_boot, bootstrap_seed=bootstrap_seed,
    )
    summary_bundle["execution_stats"] = execution_stats

    write_csv(summaries_dir / "oracle_per_question.csv", question_rows)
    write_csv(summaries_dir / "oracle_per_candidate.csv", candidate_rows)
    write_csv(summaries_dir / "oracle_method_comparison.csv", summary_bundle["method_comparison"])
    write_csv(summaries_dir / "oracle_within_method_comparisons.csv", summary_bundle["within_method_comparisons"])
    write_csv(summaries_dir / "oracle_between_method_comparisons.csv", summary_bundle["between_method_comparisons"])
    write_csv(summaries_dir / "oracle_candidate_coverage.csv", summary_bundle["candidate_coverage"])
    write_csv(summaries_dir / "oracle_rank_breakdown.csv", summary_bundle["rank_breakdown"])
    write_csv(summaries_dir / "oracle_reward_diagnostics.csv", summary_bundle["reward_diagnostics"])
    write_csv(summaries_dir / "oracle_nfe_summary.csv", summary_bundle["nfe_summary"])
    write_csv(summaries_dir / "oracle_rank1_verification.csv", summary_bundle["rank1_verification"])
    write_csv(summaries_dir / "oracle_recoverability.csv", summary_bundle["recoverability"])

    budget_val = question_rows[0]["search_budget"] if question_rows else DEFAULT_BUDGET
    figures = generate_oracle_figures(summary_bundle, summaries_dir / "figures", budget=budget_val, max_k=max_k)
    summary_bundle["figures"] = {k: {fmt: str(p) for fmt, p in paths.items()} for k, paths in figures.items()}
    save_json(summaries_dir / "oracle_summary.json", summary_bundle)

    try:
        os.sync()
    except (AttributeError, OSError):
        pass

    return {
        "question_rows": question_rows,
        "candidate_rows": candidate_rows,
        "summary": summary_bundle,
        "figures": figures,
        "summaries_dir": summaries_dir,
    }
