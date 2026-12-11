"""Offline analysis, baseline verification, statistical tests, plots, and reports
for the Compute-Matched Non-Search Self-Consistency Baseline.

Zero model calls or dataset downloads are performed here. All voting reuses
`oracle_analysis.majority_vote_candidates` for exact protocol consistency.
"""

from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dlm_project.experiments.artifacts import atomic_write_json, atomic_write_text
from dlm_project.experiments.manifests import digest
from dlm_project.experiments.sweep_report import wilson_interval, write_csv
from dlm_project.tasks.gsm8k.evaluation import extract_answer
from dlm_project.tasks.gsm8k.experiment_0 import mcnemar_exact_pvalue
from dlm_project.tasks.gsm8k.experiment_protocol import load_shared_protocol
from dlm_project.tasks.gsm8k.oracle_analysis import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    _mean_ci_bootstrap,
    majority_vote_candidates,
)

DEFAULT_MAX_K = 4

# Reference values from saved E0, E1, and Oracle 500-question evaluations.
# When per-question CSVs are supplied/discovered, metrics and paired tests are
# computed directly from per-question outcomes and verified against the manifest.
REFERENCE_BASELINE_SUMMARY: Dict[str, Dict[str, Any]] = {
    "deterministic_confidence": {
        "label": "Deterministic confidence",
        "family": "search_free_e0",
        "mean_total_nfes": 256.0,
        "accuracy_percent": 41.0,
        "sample_count": 500,
    },
    "medal_rig_b256": {
        "label": "MEDAL RIG rank-1",
        "family": "medal",
        "search_budget": 256,
        "mean_total_nfes": 506.29,
        "accuracy_percent": 44.4,
        "sample_count": 500,
    },
    "ab_medal_rig_b256": {
        "label": "AB-MEDAL RIG rank-1",
        "family": "ab_medal",
        "search_budget": 256,
        "mean_total_nfes": 506.70,
        "accuracy_percent": 47.6,
        "sample_count": 500,
    },
    "medal_rig_b512": {
        "label": "MEDAL RIG rank-1, B=512",
        "family": "medal",
        "search_budget": 512,
        "mean_total_nfes": 761.35,
        "accuracy_percent": 45.2,
        "sample_count": 500,
    },
    "ab_medal_rig_b512": {
        "label": "AB-MEDAL RIG rank-1, B=512",
        "family": "ab_medal",
        "search_budget": 512,
        "mean_total_nfes": 761.94,
        "accuracy_percent": 44.8,
        "sample_count": 500,
    },
    "medal_voting_at_3": {
        "label": "MEDAL Voting@3",
        "family": "medal",
        "search_budget": 256,
        "mean_total_nfes": 1006.86,
        "accuracy_percent": 46.4,
        "sample_count": 500,
    },
    "ab_medal_voting_at_3": {
        "label": "AB-MEDAL Voting@3",
        "family": "ab_medal",
        "search_budget": 256,
        "mean_total_nfes": 1008.10,
        "accuracy_percent": 51.2,
        "sample_count": 500,
    },
}

COMPUTE_MATCHED_PAIRINGS: Tuple[Tuple[int, str, str], ...] = (
    (1, "Stochastic decoding@1", "deterministic_confidence"),
    (2, "Self-consistency@2", "medal_rig_b256"),
    (2, "Self-consistency@2", "ab_medal_rig_b256"),
    (3, "Self-consistency@3", "medal_rig_b512"),
    (3, "Self-consistency@3", "ab_medal_rig_b512"),
    (4, "Self-consistency@4", "medal_voting_at_3"),
    (4, "Self-consistency@4", "ab_medal_voting_at_3"),
)


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for incomplete beta I_x(a, b)."""
    max_iter = 400
    eps = 1e-15
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) in pure Python math."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def clopper_pearson_interval(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if type(n) is not int or n < 0:
        raise ValueError(f"n must be a nonnegative integer, got {n!r}")
    if type(k) is not int or not 0 <= k <= n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k!r}, n={n!r}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if n == 0:
        return 0.0, 1.0

    half_alpha = alpha / 2.0
    if k == 0:
        low = 0.0
    else:
        lo, hi = 0.0, k / n
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if regularized_betainc(float(k), float(n - k + 1), mid) < half_alpha:
                lo = mid
            else:
                hi = mid
        low = 0.5 * (lo + hi)

    if k == n:
        high = 1.0
    else:
        target = 1.0 - half_alpha
        lo, hi = k / n, 1.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if regularized_betainc(float(k + 1), float(n - k), mid) > target:
                hi = mid
            else:
                lo = mid
        high = 0.5 * (lo + hi)

    return max(0.0, low), min(1.0, high)


def bonferroni_clopper_pearson_paired_ci_95(
    both_correct: int,
    comp_only: int,
    base_only: int,
    both_wrong: int,
    *,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Conservative paired difference CI via Bonferroni-combined exact Clopper-Pearson.

    Decomposes Delta = p_comp - p_base = pi_d * (2 * theta - 1), where
    pi_d = (comp_only + base_only) / N and theta = comp_only / (comp_only + base_only),
    combines exact (1 - alpha / 2) Clopper-Pearson bounds for pi_d and theta via
    Bonferroni, and returns the exact rectangle extrema over [L_pi, U_pi] x [L_theta, U_theta].
    """
    n = int(both_correct) + int(comp_only) + int(base_only) + int(both_wrong)
    n_disc = int(comp_only) + int(base_only)
    if n <= 0:
        return -1.0, 1.0

    l_pi, u_pi = clopper_pearson_interval(n_disc, n, alpha=alpha / 2.0)
    if n_disc == 0:
        l_theta, u_theta = 0.0, 1.0
    else:
        l_theta, u_theta = clopper_pearson_interval(int(comp_only), n_disc, alpha=alpha / 2.0)

    low_signed = 2.0 * l_theta - 1.0
    high_signed = 2.0 * u_theta - 1.0
    low = min(l_pi * low_signed, u_pi * low_signed)
    high = max(l_pi * high_signed, u_pi * high_signed)
    return max(-1.0, low), min(1.0, high)


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    text = str(value).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise ValueError(f"Cannot parse boolean value {value!r}")


def _parse_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    return float(value)


def _norm_answer_str(value: Any) -> Optional[str]:
    if value is None or value == "":
        return None
    text = str(value).strip()
    if text.lower() in ("none", "nan", "null"):
        return None
    parsed = extract_answer(f"#### {text}")
    return parsed if parsed is not None else text


def _verify_companion_metadata(csv_path: Path, common: Dict[str, Any]) -> Dict[str, Any]:
    """Verify companion run_manifest / config / summary metadata when available."""
    checked_files: List[str] = []
    candidates = [
        csv_path.parent / "run_manifest_test.json",
        csv_path.parent / "run_manifest.json",
        csv_path.parent.parent / "run_manifest.json",
        csv_path.parent / "oracle_summary.json",
    ]
    expected_proto = common["protocol_version"]
    expected_repo = common["model"]["repo_id"]
    expected_rev = common["model"]["revision"]
    expected_ds_rev = common["data"]["revision"]
    expected_prompt_hash = digest(common["prompt"]["template"])

    for meta_path in candidates:
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text())
        checked_files.append(str(meta_path))
        if meta.get("protocol_version") and meta["protocol_version"] != expected_proto:
            raise ValueError(
                f"Baseline protocol_version mismatch in {meta_path}: "
                f"{meta['protocol_version']} != {expected_proto}"
            )
        model_info = meta.get("model") or {}
        if model_info.get("repo_id") and model_info["repo_id"] != expected_repo:
            raise ValueError(f"Baseline model repo mismatch in {meta_path}: {model_info['repo_id']} != {expected_repo}")
        if model_info.get("revision") and model_info["revision"] != expected_rev:
            raise ValueError(f"Baseline model revision mismatch in {meta_path}: {model_info['revision']} != {expected_rev}")
        manifest_info = meta.get("manifest") or meta.get("dataset") or {}
        if manifest_info.get("revision") and manifest_info["revision"] != expected_ds_rev:
            raise ValueError(f"Baseline dataset revision mismatch in {meta_path}: {manifest_info['revision']} != {expected_ds_rev}")
        if meta.get("prompt_template_hash") and meta["prompt_template_hash"] != expected_prompt_hash:
            raise ValueError(f"Baseline prompt template hash mismatch in {meta_path}")
        sig_settings = (meta.get("resume_signature") or {}).get("settings") or {}
        sig_common = sig_settings.get("common") or {}
        if sig_common:
            if sig_common.get("generation") != common["generation"]:
                raise ValueError(f"Baseline generation schedule differs from frozen protocol in {meta_path}")
            if sig_common.get("prompt", {}).get("template") != common["prompt"]["template"]:
                raise ValueError(f"Baseline prompt differs from frozen protocol in {meta_path}")

    return {"checked_metadata_files": checked_files, "metadata_verified": bool(checked_files)}


def verify_and_join_baseline_results(
    examples: Sequence[Dict[str, Any]],
    *,
    e0_per_question_path: Optional[Path | str] = None,
    e1_per_question_path: Optional[Path | str] = None,
    oracle_per_question_path: Optional[Path | str] = None,
    common: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], Dict[str, Any]]:
    """Load and strictly verify saved E0, E1, and Oracle per-question CSVs.

    Verifies example IDs, row_ids, question text (when present), normalized
    reference answers, and companion protocol metadata before returning
    question-keyed records for paired statistical testing.
    """
    common = common or load_shared_protocol()
    manifest_by_id = {ex["example_id"]: ex for ex in examples}
    ref_ans_by_id = {
        ex_id: extract_answer(ex["reference_solution"])
        for ex_id, ex in manifest_by_id.items()
    }

    joined: Dict[str, Dict[str, Dict[str, Any]]] = {}
    audit: Dict[str, Any] = {"sources": {}, "all_verified": True}

    def _resolve_csv(path_arg: Optional[Path | str], default_names: Sequence[str]) -> Optional[Path]:
        if path_arg is None:
            return None
        p = Path(path_arg)
        if p.is_file():
            return p
        for rel in default_names:
            cand = p / rel
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"Expected baseline CSV under {p} matching one of {default_names}")

    def _validate_row_against_manifest(row: Dict[str, Any], source_name: str) -> str:
        ex_id = str(row["example_id"])
        if ex_id not in manifest_by_id:
            raise ValueError(f"{source_name}: unexpected example_id {ex_id!r} not in evaluated manifest.")
        ex = manifest_by_id[ex_id]
        if row.get("row_id") not in (None, ""):
            if int(float(row["row_id"])) != int(ex["row_id"]):
                raise ValueError(f"{source_name}: row_id mismatch on {ex_id}: {row['row_id']} != {ex['row_id']}")
        if row.get("question") not in (None, ""):
            if _norm_text(row["question"]) != _norm_text(ex["question"]):
                raise ValueError(f"{source_name}: question text mismatch on {ex_id}")
        if row.get("reference_solution") not in (None, ""):
            ref_sol_ans = extract_answer(str(row["reference_solution"]))
            if ref_sol_ans != ref_ans_by_id[ex_id]:
                raise ValueError(f"{source_name}: reference_solution mismatch on {ex_id}")
        if row.get("reference_answer") not in (None, ""):
            ref_ans = _norm_answer_str(row["reference_answer"])
            if ref_ans != ref_ans_by_id[ex_id]:
                raise ValueError(
                    f"{source_name}: reference_answer mismatch on {ex_id}: {ref_ans!r} != {ref_ans_by_id[ex_id]!r}"
                )
        return ex_id

    # 1. E0 Deterministic Confidence
    e0_csv = _resolve_csv(e0_per_question_path, ("e0_test_per_question.csv", "summaries/e0_test_per_question.csv", "e0_per_question.csv"))
    if e0_csv is not None:
        meta_audit = _verify_companion_metadata(e0_csv, common)
        with e0_csv.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        conf_map: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            if row.get("method", "confidence") != "confidence":
                continue
            ex_id = _validate_row_against_manifest(row, "E0")
            if ex_id in conf_map:
                raise ValueError(f"E0: duplicate example_id {ex_id!r}")
            conf_map[ex_id] = {
                "example_id": ex_id,
                "exact_match": _parse_bool(row["exact_match"]),
                "total_nfes": float(row.get("total_nfes") or 256.0),
            }
        joined["deterministic_confidence"] = conf_map
        audit["sources"]["deterministic_confidence"] = {
            "path": str(e0_csv),
            "count": len(conf_map),
            "question_verified": True,
            "reference_verified": True,
            **meta_audit,
        }

    # 2. E1 MEDAL & AB-MEDAL RIG Rank-1 (B=256 and B=512)
    e1_csv = _resolve_csv(e1_per_question_path, ("e1_test_per_question.csv", "summaries/e1_test_per_question.csv", "e1_per_question.csv"))
    if e1_csv is not None:
        meta_audit = _verify_companion_metadata(e1_csv, common)
        with e1_csv.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        key_for = {
            ("medal", 256): "medal_rig_b256",
            ("ab_medal", 256): "ab_medal_rig_b256",
            ("medal", 512): "medal_rig_b512",
            ("ab_medal", 512): "ab_medal_rig_b512",
        }
        e1_maps: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k in key_for.values()}
        for row in rows:
            method = str(row["method"])
            budget = int(float(row["search_budget"]))
            if (method, budget) not in key_for:
                continue
            b_key = key_for[(method, budget)]
            ex_id = _validate_row_against_manifest(row, f"E1:{b_key}")
            if ex_id in e1_maps[b_key]:
                raise ValueError(f"E1:{b_key}: duplicate example_id {ex_id!r}")
            e1_maps[b_key][ex_id] = {
                "example_id": ex_id,
                "exact_match": _parse_bool(row["exact_match"]),
                "total_nfes": float(row["total_nfes"]),
            }
        for b_key, b_map in e1_maps.items():
            if b_map:
                joined[b_key] = b_map
                audit["sources"][b_key] = {
                    "path": str(e1_csv),
                    "count": len(b_map),
                    "question_verified": True,
                    "reference_verified": True,
                    **meta_audit,
                }

    # 3. Oracle@K Voting@3 (B=256)
    ora_csv = _resolve_csv(oracle_per_question_path, ("oracle_per_question.csv", "summaries/oracle_per_question.csv"))
    if ora_csv is not None:
        meta_audit = _verify_companion_metadata(ora_csv, common)
        with ora_csv.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        ora_key_for = {"medal": "medal_voting_at_3", "ab_medal": "ab_medal_voting_at_3"}
        ora_maps: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k in ora_key_for.values()}
        for row in rows:
            method = str(row["method"])
            budget = int(float(row.get("search_budget", 256)))
            if method not in ora_key_for or budget != 256:
                continue
            b_key = ora_key_for[method]
            ex_id = _validate_row_against_manifest(row, f"Oracle:{b_key}")
            if ex_id in ora_maps[b_key]:
                raise ValueError(f"Oracle:{b_key}: duplicate example_id {ex_id!r}")
            ora_maps[b_key][ex_id] = {
                "example_id": ex_id,
                "exact_match": _parse_bool(row["majority_at_3_exact_match"]),
                "total_nfes": float(row["total_nfes_at_3"]),
            }
        for b_key, b_map in ora_maps.items():
            if b_map:
                joined[b_key] = b_map
                audit["sources"][b_key] = {
                    "path": str(ora_csv),
                    "count": len(b_map),
                    "question_verified": True,
                    "reference_verified": True,
                    **meta_audit,
                }

    return joined, audit


def evaluate_nested_prefixes(
    records_by_ex: Dict[str, List[Dict[str, Any]]],
    examples: Sequence[Dict[str, Any]],
    *,
    max_k: int = DEFAULT_MAX_K,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Evaluate nested completion prefixes 1..max_k using shared oracle majority voting.

    Expected random-selection accuracy is defined over ALL K completions,
    counting parsing failures as incorrect (`exact_match=False`).
    """
    per_question_rows: List[Dict[str, Any]] = []
    per_completion_rows: List[Dict[str, Any]] = []

    for ex in examples:
        ex_id = ex["example_id"]
        completions = sorted(records_by_ex[ex_id], key=lambda r: int(r["completion_index"]))
        if len(completions) < max_k:
            raise ValueError(f"Question {ex_id} has {len(completions)} completions, expected >= {max_k}.")
        ref_sol = ex["reference_solution"]
        ref_ans = extract_answer(ref_sol)

        for c in completions[:max_k]:
            per_completion_rows.append({
                "example_id": ex_id,
                "row_id": ex["row_id"],
                "completion_index": int(c["completion_index"]),
                "completion_slot": int(c["completion_index"]) + 1,
                "seed": int(c["seed"]),
                "temperature": float(c["temperature"]),
                "predicted_answer": c["predicted_answer"],
                "reference_answer": ref_ans,
                "parse_success": bool(c["parse_success"]),
                "exact_match": bool(c["exact_match"]),
                "completion_nfes": int(c["completion_nfes"]),
                "completion_wall_seconds": float(c.get("completion_wall_seconds", 0.0) or 0.0),
                "first_terminator_position": c.get("first_terminator_position"),
            })

        c0 = completions[0]
        for k in range(1, max_k + 1):
            prefix = completions[:k]
            vote = majority_vote_candidates(prefix, ref_sol)
            oracle_ok = any(bool(c["exact_match"]) for c in prefix)
            # Expected random selection over ALL K completions (parsing failures count as 0).
            random_exp = sum(1.0 for c in prefix if bool(c["exact_match"])) / k
            correct_cnt = sum(1 for c in prefix if bool(c["exact_match"]))
            parsed_cnt = sum(1 for c in prefix if bool(c["parse_success"]))
            distinct_valid = len({c["predicted_answer"] for c in prefix if bool(c["parse_success"]) and c["predicted_answer"] is not None})
            total_nfes = sum(int(c["completion_nfes"]) for c in prefix)

            voting_ans = vote["predicted_answer"]
            voting_parsed = bool(vote["parse_success"])
            voting_ok = bool(vote["exact_match"])
            differs_c1 = voting_ans != c0["predicted_answer"]
            overruled_c1 = bool(c0["parse_success"] and voting_parsed and voting_ans != c0["predicted_answer"])
            rescued_c1 = bool((not c0["parse_success"]) and voting_parsed)
            flipped_w2r = bool((not c0["exact_match"]) and voting_ok)
            flipped_r2w = bool(c0["exact_match"] and (not voting_ok))

            disagree_both_parsed = None
            non_agree_any = None
            one_parse_fail = None
            both_parse_fail = None
            if k == 2:
                c1 = prefix[1]
                p0, p1 = bool(c0["parse_success"]), bool(c1["parse_success"])
                both_agree = p0 and p1 and c0["predicted_answer"] == c1["predicted_answer"]
                disagree_both_parsed = p0 and p1 and c0["predicted_answer"] != c1["predicted_answer"]
                one_parse_fail = (p0 != p1)
                both_parse_fail = (not p0) and (not p1)
                non_agree_any = not both_agree

            per_question_rows.append({
                "example_id": ex_id,
                "row_id": ex["row_id"],
                "k": k,
                "config_label": "Stochastic decoding@1" if k == 1 else f"Self-consistency@{k}",
                "temperature": float(c0["temperature"]),
                "reference_answer": ref_ans,
                "voting_predicted_answer": voting_ans,
                "voting_parse_success": voting_parsed,
                "voting_exact_match": voting_ok,
                "voting_winner_votes": int(vote["winner_votes"]),
                "voting_valid_votes": int(vote["valid_votes"]),
                "voting_tie_broken": bool(vote["tie_broken"]),
                "voting_ge2_valid_votes": int(vote["valid_votes"]) >= 2,
                "oracle_exact_match": oracle_ok,
                "oracle_voting_gap": float(oracle_ok) - float(voting_ok),
                "random_expected": random_exp,
                "correct_completions_count": correct_cnt,
                "parsed_completions_count": parsed_cnt,
                "distinct_valid_answers": distinct_valid,
                "total_nfes": total_nfes,
                "c1_predicted_answer": c0["predicted_answer"],
                "c1_parse_success": bool(c0["parse_success"]),
                "c1_exact_match": bool(c0["exact_match"]),
                "differs_from_c1": differs_c1,
                "overruled_c1": overruled_c1,
                "rescued_c1_parse_fail": rescued_c1,
                "flipped_wrong_to_right": flipped_w2r,
                "flipped_right_to_wrong": flipped_r2w,
                "k2_both_parsed_disagree": disagree_both_parsed,
                "k2_non_agreement": non_agree_any,
                "k2_one_parse_fail": one_parse_fail,
                "k2_both_parse_fail": both_parse_fail,
                "vote_counts": json.dumps(vote["vote_counts"], sort_keys=True),
            })

    return per_question_rows, per_completion_rows


def compute_paired_binary_stats(
    base_flags: Sequence[bool],
    comp_flags: Sequence[bool],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Compute 2x2 paired contingency, McNemar p, Bonferroni Clopper-Pearson CI, and bootstrap CI."""
    n = len(base_flags)
    if n != len(comp_flags):
        raise ValueError("Paired sequences must have identical length.")
    both_correct = sum(1 for b, c in zip(base_flags, comp_flags) if bool(b) and bool(c))
    comp_only = sum(1 for b, c in zip(base_flags, comp_flags) if (not bool(b)) and bool(c))
    base_only = sum(1 for b, c in zip(base_flags, comp_flags) if bool(b) and (not bool(c)))
    both_wrong = sum(1 for b, c in zip(base_flags, comp_flags) if (not bool(b)) and (not bool(c)))

    base_acc = (both_correct + base_only) / n if n else 0.0
    comp_acc = (both_correct + comp_only) / n if n else 0.0
    delta = comp_acc - base_acc
    p_val = mcnemar_exact_pvalue(comp_only, base_only)
    bcp_lo, bcp_hi = bonferroni_clopper_pearson_paired_ci_95(
        both_correct, comp_only, base_only, both_wrong
    )
    diffs = [float(bool(c)) - float(bool(b)) for b, c in zip(base_flags, comp_flags)]
    _, boot_lo, boot_hi = _mean_ci_bootstrap(diffs, n_boot=n_boot, seed=bootstrap_seed)

    return {
        "paired_questions": n,
        "baseline_accuracy": base_acc,
        "baseline_accuracy_percent": 100.0 * base_acc,
        "comparison_accuracy": comp_acc,
        "comparison_accuracy_percent": 100.0 * comp_acc,
        "accuracy_delta": delta,
        "accuracy_delta_percent": 100.0 * delta,
        "both_correct": both_correct,
        "comparison_only_correct": comp_only,
        "baseline_only_correct": base_only,
        "both_wrong": both_wrong,
        "mcnemar_exact_p": p_val,
        "bonferroni_cp_ci_95_low_percent": 100.0 * bcp_lo,
        "bonferroni_cp_ci_95_high_percent": 100.0 * bcp_hi,
        "bootstrap_ci_95_low_percent": 100.0 * boot_lo,
        "bootstrap_ci_95_high_percent": 100.0 * boot_hi,
    }


def compute_aggregate_tables(
    per_question_rows: Sequence[Dict[str, Any]],
    per_completion_rows: Sequence[Dict[str, Any]],
    *,
    stage: str,
    max_k: int = DEFAULT_MAX_K,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Compute all required aggregate tables across K = 1..max_k."""
    agg_rows: List[Dict[str, Any]] = []
    correct_dist_rows: List[Dict[str, Any]] = []
    oracle_vs_voting_paired: List[Dict[str, Any]] = []

    for k in range(1, max_k + 1):
        sub_q = [r for r in per_question_rows if int(r["k"]) == k]
        n = len(sub_q)
        if not n:
            continue
        sub_c = [r for r in per_completion_rows if int(r["completion_index"]) < k]

        v_correct = sum(1 for r in sub_q if r["voting_exact_match"])
        v_parsed = sum(1 for r in sub_q if r["voting_parse_success"])
        v_lo, v_hi = wilson_interval(v_correct, n)

        o_correct = sum(1 for r in sub_q if r["oracle_exact_match"])
        o_lo, o_hi = wilson_interval(o_correct, n)

        rand_mean, rand_lo, rand_hi = _mean_ci_bootstrap(
            [r["random_expected"] for r in sub_q], n_boot=n_boot, seed=bootstrap_seed
        )

        comp_total = len(sub_c)
        comp_parsed = sum(1 for c in sub_c if c["parse_success"])
        comp_correct = sum(1 for c in sub_c if c["exact_match"])

        mean_total_nfes = sum(r["total_nfes"] for r in sub_q) / n
        total_nfes_sum = sum(r["total_nfes"] for r in sub_q)

        tie_cnt = sum(1 for r in sub_q if r["voting_tie_broken"])
        ge2_valid_cnt = sum(1 for r in sub_q if r["voting_ge2_valid_votes"])
        distinct_vals = [r["distinct_valid_answers"] for r in sub_q]
        correct_vals = [r["correct_completions_count"] for r in sub_q]

        diff_c1_cnt = sum(1 for r in sub_q if r["differs_from_c1"])
        overruled_c1_cnt = sum(1 for r in sub_q if r["overruled_c1"])
        rescued_c1_cnt = sum(1 for r in sub_q if r["rescued_c1_parse_fail"])
        w2r_cnt = sum(1 for r in sub_q if r["flipped_wrong_to_right"])
        r2w_cnt = sum(1 for r in sub_q if r["flipped_right_to_wrong"])

        disagree_valid_rate = None
        non_agree_rate = None
        one_fail_rate = None
        both_fail_rate = None
        if k == 2:
            disagree_valid_rate = sum(1 for r in sub_q if r["k2_both_parsed_disagree"]) / n
            non_agree_rate = sum(1 for r in sub_q if r["k2_non_agreement"]) / n
            one_fail_rate = sum(1 for r in sub_q if r["k2_one_parse_fail"]) / n
            both_fail_rate = sum(1 for r in sub_q if r["k2_both_parse_fail"]) / n

        gap_stats = compute_paired_binary_stats(
            [r["voting_exact_match"] for r in sub_q],
            [r["oracle_exact_match"] for r in sub_q],
            n_boot=n_boot,
            bootstrap_seed=bootstrap_seed,
        )
        oracle_vs_voting_paired.append({
            "k": k,
            "config_label": sub_q[0]["config_label"],
            "comparison": f"Oracle@{k} vs Voting@{k}",
            **gap_stats,
        })

        agg_rows.append({
            "stage": stage,
            "k": k,
            "config_label": sub_q[0]["config_label"],
            "temperature": sub_q[0]["temperature"],
            "sample_count": n,
            "voting_correct_count": v_correct,
            "voting_accuracy": v_correct / n,
            "voting_accuracy_percent": 100.0 * v_correct / n,
            "voting_ci_95_low": v_lo,
            "voting_ci_95_high": v_hi,
            "voting_ci_95_low_percent": 100.0 * v_lo,
            "voting_ci_95_high_percent": 100.0 * v_hi,
            "voting_parse_rate": v_parsed / n,
            "voting_parse_rate_percent": 100.0 * v_parsed / n,
            "completion_parse_rate": (comp_parsed / comp_total) if comp_total else 0.0,
            "completion_parse_rate_percent": (100.0 * comp_parsed / comp_total) if comp_total else 0.0,
            "oracle_correct_count": o_correct,
            "oracle_accuracy": o_correct / n,
            "oracle_accuracy_percent": 100.0 * o_correct / n,
            "oracle_ci_95_low": o_lo,
            "oracle_ci_95_high": o_hi,
            "oracle_ci_95_low_percent": 100.0 * o_lo,
            "oracle_ci_95_high_percent": 100.0 * o_hi,
            "oracle_voting_gap_percent": 100.0 * ((o_correct - v_correct) / n),
            "oracle_voting_gap_bonferroni_cp_low_percent": gap_stats["bonferroni_cp_ci_95_low_percent"],
            "oracle_voting_gap_bonferroni_cp_high_percent": gap_stats["bonferroni_cp_ci_95_high_percent"],
            "oracle_voting_gap_bootstrap_low_percent": gap_stats["bootstrap_ci_95_low_percent"],
            "oracle_voting_gap_bootstrap_high_percent": gap_stats["bootstrap_ci_95_high_percent"],
            "oracle_voting_mcnemar_p": gap_stats["mcnemar_exact_p"],
            "random_expected_accuracy": rand_mean,
            "random_expected_percent": 100.0 * rand_mean,
            "random_ci_95_low": rand_lo,
            "random_ci_95_high": rand_hi,
            "random_ci_95_low_percent": 100.0 * rand_lo,
            "random_ci_95_high_percent": 100.0 * rand_hi,
            "mean_individual_completion_accuracy": (comp_correct / comp_total) if comp_total else 0.0,
            "mean_individual_completion_accuracy_percent": (100.0 * comp_correct / comp_total) if comp_total else 0.0,
            "mean_distinct_valid_answers": sum(distinct_vals) / n,
            "median_distinct_valid_answers": float(median(distinct_vals)),
            "mean_correct_completions_per_question": sum(correct_vals) / n,
            "voting_tie_count": tie_cnt,
            "voting_tie_rate": tie_cnt / n,
            "voting_tie_rate_percent": 100.0 * tie_cnt / n,
            "voting_tie_rate_among_ge2_valid_percent": (100.0 * tie_cnt / ge2_valid_cnt) if ge2_valid_cnt else 0.0,
            "voting_at_2_disagreement_valid_rate_percent": (100.0 * disagree_valid_rate) if disagree_valid_rate is not None else None,
            "voting_at_2_non_agreement_rate_percent": (100.0 * non_agree_rate) if non_agree_rate is not None else None,
            "voting_at_2_one_parse_fail_rate_percent": (100.0 * one_fail_rate) if one_fail_rate is not None else None,
            "voting_at_2_both_parse_fail_rate_percent": (100.0 * both_fail_rate) if both_fail_rate is not None else None,
            "differs_from_c1_count": diff_c1_cnt,
            "differs_from_c1_rate": diff_c1_cnt / n,
            "differs_from_c1_rate_percent": 100.0 * diff_c1_cnt / n,
            "overruled_c1_count": overruled_c1_cnt,
            "overruled_c1_rate_percent": 100.0 * overruled_c1_cnt / n,
            "rescued_c1_parse_fail_count": rescued_c1_cnt,
            "rescued_c1_parse_fail_rate_percent": 100.0 * rescued_c1_cnt / n,
            "flipped_wrong_to_right_count": w2r_cnt,
            "flipped_right_to_wrong_count": r2w_cnt,
            "mean_total_nfes": mean_total_nfes,
            "total_nfes_sum": total_nfes_sum,
            "correct_answers_per_1000_nfes": (1000.0 * v_correct / total_nfes_sum) if total_nfes_sum else 0.0,
            "oracle_correct_per_1000_nfes": (1000.0 * o_correct / total_nfes_sum) if total_nfes_sum else 0.0,
        })

        dist_counts = Counter(correct_vals)
        for m in range(0, k + 1):
            cnt = dist_counts.get(m, 0)
            correct_dist_rows.append({
                "stage": stage,
                "k": k,
                "correct_completions": m,
                "question_count": cnt,
                "total_questions": n,
                "percentage": 100.0 * cnt / n,
            })

    # Individual completion slot breakdown (slots 1..max_k)
    slot_rows: List[Dict[str, Any]] = []
    for idx in range(max_k):
        sub_slot = [c for c in per_completion_rows if int(c["completion_index"]) == idx]
        ns = len(sub_slot)
        if not ns:
            continue
        corr = sum(1 for c in sub_slot if c["exact_match"])
        parsed = sum(1 for c in sub_slot if c["parse_success"])
        lo, hi = wilson_interval(corr, ns)
        slot_rows.append({
            "stage": stage,
            "completion_index": idx,
            "completion_slot": idx + 1,
            "sample_count": ns,
            "correct_count": corr,
            "accuracy": corr / ns,
            "accuracy_percent": 100.0 * corr / ns,
            "ci_95_low_percent": 100.0 * lo,
            "ci_95_high_percent": 100.0 * hi,
            "parse_rate_percent": 100.0 * parsed / ns,
            "mean_nfes": sum(c["completion_nfes"] for c in sub_slot) / ns,
        })

    return {
        "aggregate": agg_rows,
        "individual_slots": slot_rows,
        "correct_distribution": correct_dist_rows,
        "oracle_vs_voting_paired": oracle_vs_voting_paired,
    }


def compute_compute_matched_comparisons(
    agg_rows: Sequence[Dict[str, Any]],
    per_question_rows: Sequence[Dict[str, Any]],
    joined_baselines: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build compute-matched summary table and paired exact statistical test table."""
    agg_by_k = {int(r["k"]): r for r in agg_rows}
    pq_by_k: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for row in per_question_rows:
        pq_by_k.setdefault(int(row["k"]), {})[row["example_id"]] = row

    def _baseline_summary_row(b_key: str) -> Dict[str, Any]:
        ref = REFERENCE_BASELINE_SUMMARY[b_key]
        if b_key in joined_baselines and joined_baselines[b_key]:
            b_map = joined_baselines[b_key]
            n = len(b_map)
            corr = sum(1 for r in b_map.values() if r["exact_match"])
            mean_nfe = sum(r["total_nfes"] for r in b_map.values()) / n
            total_nfe = sum(r["total_nfes"] for r in b_map.values())
            lo, hi = wilson_interval(corr, n)
            return {
                "method_key": b_key,
                "method": ref["label"],
                "source": "verified_saved_csv",
                "sample_count": n,
                "correct_count": corr,
                "mean_total_nfes": mean_nfe,
                "accuracy_percent": 100.0 * corr / n,
                "ci_95_low_percent": 100.0 * lo,
                "ci_95_high_percent": 100.0 * hi,
                "correct_per_1000_nfes": (1000.0 * corr / total_nfe) if total_nfe else 0.0,
            }
        n = int(ref["sample_count"])
        corr = int(round(ref["accuracy_percent"] * n / 100.0))
        lo, hi = wilson_interval(corr, n)
        return {
            "method_key": b_key,
            "method": ref["label"],
            "source": "reference_summary",
            "sample_count": n,
            "correct_count": corr,
            "mean_total_nfes": ref["mean_total_nfes"],
            "accuracy_percent": ref["accuracy_percent"],
            "ci_95_low_percent": 100.0 * lo,
            "ci_95_high_percent": 100.0 * hi,
            "correct_per_1000_nfes": 1000.0 * (ref["accuracy_percent"] / 100.0) / ref["mean_total_nfes"],
        }

    def _sc_summary_row(k: int) -> Optional[Dict[str, Any]]:
        r = agg_by_k.get(k)
        if not r:
            return None
        return {
            "method_key": f"sc_at_{k}",
            "method": r["config_label"],
            "source": "this_experiment",
            "sample_count": r["sample_count"],
            "correct_count": r["voting_correct_count"],
            "mean_total_nfes": r["mean_total_nfes"],
            "accuracy_percent": r["voting_accuracy_percent"],
            "ci_95_low_percent": r["voting_ci_95_low_percent"],
            "ci_95_high_percent": r["voting_ci_95_high_percent"],
            "correct_per_1000_nfes": r["correct_answers_per_1000_nfes"],
        }

    # Exact Section 5 ordering
    ordered_specs = [
        ("baseline", "deterministic_confidence"),
        ("sc", 1),
        ("sc", 2),
        ("baseline", "medal_rig_b256"),
        ("baseline", "ab_medal_rig_b256"),
        ("sc", 3),
        ("baseline", "medal_rig_b512"),
        ("baseline", "ab_medal_rig_b512"),
        ("sc", 4),
        ("baseline", "medal_voting_at_3"),
        ("baseline", "ab_medal_voting_at_3"),
    ]
    comparison_table: List[Dict[str, Any]] = []
    for kind, arg in ordered_specs:
        row = _baseline_summary_row(arg) if kind == "baseline" else _sc_summary_row(arg)
        if row is not None:
            comparison_table.append(row)

    paired_rows: List[Dict[str, Any]] = []
    for k, sc_label, b_key in COMPUTE_MATCHED_PAIRINGS:
        if k not in pq_by_k or b_key not in joined_baselines or not joined_baselines[b_key]:
            continue
        sc_map = pq_by_k[k]
        b_map = joined_baselines[b_key]
        common_ids = [ex_id for ex_id in sc_map if ex_id in b_map]
        if not common_ids:
            continue
        sc_flags = [bool(sc_map[eid]["voting_exact_match"]) for eid in common_ids]
        b_flags = [bool(b_map[eid]["exact_match"]) for eid in common_ids]
        stats = compute_paired_binary_stats(
            b_flags, sc_flags, n_boot=n_boot, bootstrap_seed=bootstrap_seed
        )
        sc_mean_nfe = sum(sc_map[eid]["total_nfes"] for eid in common_ids) / len(common_ids)
        b_mean_nfe = sum(b_map[eid]["total_nfes"] for eid in common_ids) / len(common_ids)
        paired_rows.append({
            "k": k,
            "sc_method": sc_label,
            "baseline_key": b_key,
            "baseline_method": REFERENCE_BASELINE_SUMMARY[b_key]["label"],
            "sc_mean_total_nfes": sc_mean_nfe,
            "baseline_mean_total_nfes": b_mean_nfe,
            "nfe_difference": sc_mean_nfe - b_mean_nfe,
            "sc_accuracy_percent": stats["comparison_accuracy_percent"],
            "baseline_accuracy_percent": stats["baseline_accuracy_percent"],
            "delta_sc_minus_baseline_percent": stats["accuracy_delta_percent"],
            "bonferroni_cp_ci_95_low_percent": stats["bonferroni_cp_ci_95_low_percent"],
            "bonferroni_cp_ci_95_high_percent": stats["bonferroni_cp_ci_95_high_percent"],
            "bootstrap_ci_95_low_percent": stats["bootstrap_ci_95_low_percent"],
            "bootstrap_ci_95_high_percent": stats["bootstrap_ci_95_high_percent"],
            "paired_questions": stats["paired_questions"],
            "both_correct": stats["both_correct"],
            "sc_only_correct": stats["comparison_only_correct"],
            "baseline_only_correct": stats["baseline_only_correct"],
            "both_wrong": stats["both_wrong"],
            "mcnemar_exact_p": stats["mcnemar_exact_p"],
        })

    return comparison_table, paired_rows


def _save_fig(fig: plt.Figure, stem: Path) -> Dict[str, Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    for fmt, target in (("png", png_path), ("pdf", pdf_path)):
        tmp = target.with_suffix(target.suffix + ".tmp")
        fig.savefig(tmp, format=fmt, dpi=220, bbox_inches="tight")
        tmp.replace(target)
    plt.close(fig)
    return {"png": png_path, "pdf": pdf_path}


def generate_self_consistency_figures(
    summary_bundle: Dict[str, Any],
    figures_dir: Path | str,
) -> Dict[str, Dict[str, Path]]:
    """Generate the 3 required publication figures (PNG + PDF)."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, Dict[str, Path]] = {}

    agg_rows = summary_bundle.get("aggregate", [])
    comp_table = summary_bundle.get("compute_matched_comparison", [])
    dist_rows = summary_bundle.get("correct_distribution", [])

    # 1. Accuracy vs. Total NFEs
    if comp_table or agg_rows:
        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        sc_pts = [r for r in comp_table if r["method_key"].startswith("sc_at_")]
        if sc_pts:
            sc_pts.sort(key=lambda r: r["mean_total_nfes"])
            xs = [r["mean_total_nfes"] for r in sc_pts]
            ys = [r["accuracy_percent"] for r in sc_pts]
            yerr = [
                [max(0.0, y - r["ci_95_low_percent"]) for y, r in zip(ys, sc_pts)],
                [max(0.0, r["ci_95_high_percent"] - y) for y, r in zip(ys, sc_pts)],
            ]
            ax.errorbar(
                xs, ys, yerr=yerr, fmt="o-", lw=2.3, markersize=7, capsize=4,
                color="#0f766e", label="Stochastic / Self-Consistency (Search-Free)", zorder=4,
            )
            for r in sc_pts:
                ax.annotate(
                    f"SC@{r['method_key'][-1]} ({r['accuracy_percent']:.1f}%)",
                    (r["mean_total_nfes"], r["accuracy_percent"]),
                    textcoords="offset points", xytext=(0, -16), ha="center",
                    fontsize=8.5, color="#0f766e", fontweight="bold",
                )

        style_map = {
            "deterministic_confidence": ("#475569", "s", "Deterministic E0 Confidence"),
            "medal_rig_b256": ("#2b5c8f", "^", "MEDAL (RIG rank-1)"),
            "medal_rig_b512": ("#2b5c8f", "^", None),
            "medal_voting_at_3": ("#2b5c8f", "D", "MEDAL (Voting@3)"),
            "ab_medal_rig_b256": ("#d95f02", "^", "AB-MEDAL (RIG rank-1)"),
            "ab_medal_rig_b512": ("#d95f02", "^", None),
            "ab_medal_voting_at_3": ("#d95f02", "D", "AB-MEDAL (Voting@3)"),
        }
        for group_keys, color, linestyle in (
            (["medal_rig_b256", "medal_rig_b512"], "#2b5c8f", "--"),
            (["ab_medal_rig_b256", "ab_medal_rig_b512"], "#d95f02", "--"),
        ):
            pts = [r for r in comp_table if r["method_key"] in group_keys]
            if len(pts) == 2:
                pts.sort(key=lambda r: r["mean_total_nfes"])
                ax.plot(
                    [p["mean_total_nfes"] for p in pts],
                    [p["accuracy_percent"] for p in pts],
                    linestyle=linestyle, lw=1.4, color=color, alpha=0.6, zorder=2,
                )

        seen_labels = set()
        for r in comp_table:
            key = r["method_key"]
            if key not in style_map:
                continue
            color, marker, lbl = style_map[key]
            use_lbl = lbl if (lbl and lbl not in seen_labels) else None
            if use_lbl:
                seen_labels.add(use_lbl)
            y = r["accuracy_percent"]
            ax.errorbar(
                r["mean_total_nfes"], y,
                yerr=[[max(0.0, y - r["ci_95_low_percent"])], [max(0.0, r["ci_95_high_percent"] - y)]],
                fmt=marker, markersize=7.5, capsize=3.5, color=color, label=use_lbl, zorder=5,
            )
            offset_y = 9 if "ab_medal" in key else (-14 if "medal_rig_b512" in key else 8)
            ax.annotate(
                f"{r['method']} ({y:.1f}%)",
                (r["mean_total_nfes"], y),
                textcoords="offset points", xytext=(0, offset_y), ha="center",
                fontsize=7.5, color=color,
            )

        ax.set_xlabel("Mean Total NFEs per Question", fontsize=10.5)
        ax.set_ylabel("GSM8K Accuracy (%) [95% Wilson CI]", fontsize=10.5)
        ax.set_title("Fig 1: Compute-Matched Accuracy vs. Total NFEs", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.margins(x=0.12, y=0.14)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)
        fig.tight_layout()
        exported["fig1_accuracy_vs_total_nfes"] = _save_fig(fig, out_dir / "fig1_accuracy_vs_total_nfes")

    # 2. Oracle@K vs Voting@K vs Random@K
    if agg_rows:
        fig, ax = plt.subplots(figsize=(8.2, 4.9))
        ordered = sorted(agg_rows, key=lambda r: r["k"])
        ks = [r["k"] for r in ordered]

        for y_key, lo_key, hi_key, label, color, marker, ls in (
            ("oracle_accuracy_percent", "oracle_ci_95_low_percent", "oracle_ci_95_high_percent",
             "Oracle@K (Upper Bound)", "#7c3aed", "^", "--"),
            ("voting_accuracy_percent", "voting_ci_95_low_percent", "voting_ci_95_high_percent",
             "Self-Consistency Voting@K", "#0f766e", "o", "-"),
            ("random_expected_percent", "random_ci_95_low_percent", "random_ci_95_high_percent",
             "Expected Random Selection (All K)", "#64748b", "s", ":"),
        ):
            ys = [r[y_key] for r in ordered]
            yerr = [
                [max(0.0, y - r[lo_key]) for y, r in zip(ys, ordered)],
                [max(0.0, r[hi_key] - y) for y, r in zip(ys, ordered)],
            ]
            ax.errorbar(
                ks, ys, yerr=yerr, fmt=marker, linestyle=ls, lw=2.1, markersize=7,
                capsize=4, color=color, label=label, zorder=4,
            )
            for k_val, y_val in zip(ks, ys):
                ax.annotate(
                    f"{y_val:.1f}%", (k_val, y_val), textcoords="offset points",
                    xytext=(0, 8 if y_key != "random_expected_percent" else -14),
                    ha="center", fontsize=8.5, color=color, fontweight="bold",
                )

        # Annotate Oracle - Voting gap
        for r in ordered:
            mid_y = 0.5 * (r["oracle_accuracy_percent"] + r["voting_accuracy_percent"])
            if r["oracle_voting_gap_percent"] > 0.5:
                ax.annotate(
                    f"gap {r['oracle_voting_gap_percent']:.1f}pp",
                    (r["k"], mid_y), textcoords="offset points", xytext=(14, 0),
                    ha="left", va="center", fontsize=7.5, color="#4b5563",
                )

        ax.set_xticks(ks)
        ax.set_xticklabels([f"K={k}\n({256 * k} NFEs)" for k in ks], fontsize=9.5)
        ax.set_ylabel("GSM8K Accuracy (%)", fontsize=10.5)
        ax.set_title("Fig 2: Oracle@K vs. Voting@K Self-Consistency Scaling", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.margins(x=0.18, y=0.14)
        ax.legend(loc="best", fontsize=8.5, frameon=True)
        fig.tight_layout()
        exported["fig2_oracle_vs_voting_accuracy"] = _save_fig(fig, out_dir / "fig2_oracle_vs_voting_accuracy")

    # 3. Distribution of Correct Completions per Question
    if dist_rows:
        max_k = max(int(r["k"]) for r in dist_rows)
        sub_max = sorted([r for r in dist_rows if int(r["k"]) == max_k], key=lambda r: int(r["correct_completions"]))
        if sub_max:
            fig, ax = plt.subplots(figsize=(8.0, 4.7))
            xs = [int(r["correct_completions"]) for r in sub_max]
            pcts = [float(r["percentage"]) for r in sub_max]
            cnts = [int(r["question_count"]) for r in sub_max]
            colors = ["#d73027" if m == 0 else ("#7fbf7b" if m < max_k else "#1b7837") for m in xs]
            bars = ax.bar(xs, pcts, width=0.58, color=colors, edgecolor="#1f2937", linewidth=0.9, zorder=3)
            for bar, pct, cnt in zip(bars, pcts, cnts):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    pct + 1.2,
                    f"{pct:.1f}%\n(n={cnt})",
                    ha="center", va="bottom", fontsize=9, fontweight="bold",
                )
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{m} / {max_k}" for m in xs], fontsize=10)
            ax.set_xlabel(f"Number of Correct Completions per Question (out of K={max_k})", fontsize=10)
            ax.set_ylabel("Share of Questions (%)", fontsize=10)
            ax.set_ylim(0, max(pcts, default=50) * 1.22 + 5)
            ax.set_title(f"Fig 3: Distribution of Correct Completions per Question (K={max_k})", fontsize=12, fontweight="bold")
            ax.grid(True, axis="y", linestyle="--", alpha=0.4, zorder=0)
            fig.tight_layout()
            exported["fig3_correct_completions_distribution"] = _save_fig(
                fig, out_dir / "fig3_correct_completions_distribution"
            )

    return exported


def render_experiment_report(
    summary_bundle: Dict[str, Any],
    *,
    stage: str,
    temperature: float,
    validation_selection: Optional[Dict[str, Any]] = None,
    gumbel_profile: Optional[Dict[str, Any]] = None,
    join_audit: Optional[Dict[str, Any]] = None,
) -> str:
    """Render a concise experiment report suitable for dashboard and paper integration."""
    agg_rows = summary_bundle.get("aggregate", [])
    comp_table = summary_bundle.get("compute_matched_comparison", [])
    paired_rows = summary_bundle.get("paired_tests", [])
    slot_rows = summary_bundle.get("individual_slots", [])
    dist_rows = summary_bundle.get("correct_distribution", [])
    n_questions = agg_rows[0]["sample_count"] if agg_rows else 0

    lines = [
        "# Compute-Matched Non-Search Stochastic Self-Consistency Report",
        "",
        f"- **Stage**: `{stage}` ($N = {n_questions}$ questions)",
        f"- **Frozen Temperature**: $T = {temperature:g}$ (confidence-based unmasking, `token_probability`, `256/256/256`, early stopping disabled)",
        "- **Dual Sampling Effect**: Because `commit_from_logits` scores each masked position by the unscaled model probability of its Gumbel-sampled token $p_\\theta(\\hat{v}_j \\mid j, s_t)$, nonzero temperature alters **both token identity and unmasking order**.",
        "- **Voting Protocol**: Reuses `oracle_analysis.majority_vote_candidates` (normalized `Decimal` answers, parse failures excluded, ties broken deterministically by earliest first appearance in completion order, all-unparsed marked incorrect, references never used during selection).",
        "- **Random Selection Definition**: Expected accuracy over **all $K$ completions**, counting parsing failures as incorrect.",
        "",
    ]

    if validation_selection:
        lines += [
            "## 1. Validation Temperature Selection",
            "",
            f"- **Validation Cohort**: `{validation_selection.get('validation_split', 'unknown')}` ($N = {validation_selection.get('sample_count', '?')}$)",
            f"- **Selected & Frozen Temperature**: **$T^* = {validation_selection['selected_temperature']:g}$** (selected by highest `Voting@4` accuracy; ties broken deterministically toward lower $T$)",
            "",
            "| Temperature | Cohort N | Voting@4 (%) | Canonical-20 Voting@4 (%) | Oracle@4 (%) | Parse Rate (%) | Selected |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
        val_rows = validation_selection.get("results_by_temperature") or validation_selection.get("candidates", [])
        for row in val_rows:
            v_acc = float(row.get("voting_at_k_accuracy_percent", row.get("voting_accuracy_percent", 0.0)))
            o_acc = float(row.get("oracle_at_k_accuracy_percent", row.get("oracle_accuracy_percent", 0.0)))
            c20 = row.get("canonical_20_voting_at_k_accuracy_percent")
            c20_str = f"{float(c20):.2f}" if c20 is not None else "—"
            sel_str = "Yes ($T^*$)" if row.get("is_selected") else "No"
            lines.append(
                f"| {row['temperature']:g} | {row['sample_count']} | {v_acc:.2f} | "
                f"{c20_str} | {o_acc:.2f} | {float(row['voting_parse_rate_percent']):.2f} | {sel_str} |"
            )
        lines.append("")

    if agg_rows:
        lines += [
            "## 2. Self-Consistency Metrics Across Prefix Budgets ($K = 1..4$)",
            "",
            "| Configuration | NFEs | Voting Acc % (95% Wilson CI) | Oracle@K % | Gap (pp) | Random@K % (All K) | Mean Indiv % | Vote Parse % | Comp Parse % | Distinct Ans | Correct/Q | Tie Rate % | Differs vs C1 % | Correct / 1k NFEs |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in agg_rows:
            ci = f"{r['voting_accuracy_percent']:.2f} ({r['voting_ci_95_low_percent']:.1f}–{r['voting_ci_95_high_percent']:.1f})"
            lines.append(
                f"| {r['config_label']} | {r['mean_total_nfes']:.0f} | {ci} | "
                f"{r['oracle_accuracy_percent']:.2f} | {r['oracle_voting_gap_percent']:.2f} | "
                f"{r['random_expected_percent']:.2f} | {r['mean_individual_completion_accuracy_percent']:.2f} | "
                f"{r['voting_parse_rate_percent']:.2f} | {r['completion_parse_rate_percent']:.2f} | "
                f"{r['mean_distinct_valid_answers']:.2f} | {r['mean_correct_completions_per_question']:.2f} | "
                f"{r['voting_tie_rate_percent']:.2f} | {r['differs_from_c1_rate_percent']:.2f} | "
                f"{r['correct_answers_per_1000_nfes']:.3f} |"
            )
        lines.append("")

        k2_row = next((r for r in agg_rows if int(r["k"]) == 2), None)
        if k2_row is not None:
            lines += [
                "### Voting@2 Disagreement & Tie Breakdown",
                f"- **Valid disagreement (both parsed, distinct answers = 1-1 tie)**: {k2_row['voting_at_2_disagreement_valid_rate_percent']:.2f}%",
                f"- **Total non-agreement (distinct or parse failure)**: {k2_row['voting_at_2_non_agreement_rate_percent']:.2f}% "
                f"(one parse failure: {k2_row['voting_at_2_one_parse_fail_rate_percent']:.2f}%, "
                f"both parse failure: {k2_row['voting_at_2_both_parse_fail_rate_percent']:.2f}%)",
                "",
            ]

    if slot_rows:
        lines += [
            "### Individual Completion Slot Accuracy",
            "",
            "| Slot | N | Accuracy % (95% Wilson CI) | Parse Rate % |",
            "|---:|---:|---:|---:|",
        ]
        for s in slot_rows:
            lines.append(
                f"| Completion {s['completion_slot']} | {s['sample_count']} | "
                f"{s['accuracy_percent']:.2f} ({s['ci_95_low_percent']:.1f}–{s['ci_95_high_percent']:.1f}) | "
                f"{s['parse_rate_percent']:.2f} |"
            )
        lines.append("")

    if dist_rows:
        max_k = max(int(r["k"]) for r in dist_rows)
        sub_max = [r for r in dist_rows if int(r["k"]) == max_k]
        lines += [
            f"### Distribution of Correct Completions per Question ($K = {max_k}$)",
            "",
            "| Correct Completions | Questions | Share (%) |",
            "|---:|---:|---:|",
        ]
        for d in sub_max:
            lines.append(f"| {d['correct_completions']} / {max_k} | {d['question_count']} | {d['percentage']:.2f} |")
        lines.append("")

    if comp_table:
        lines += [
            "## 3. Compute-Matched Comparison Table",
            "",
            "| Method | Source | N | Mean Total NFEs | Accuracy % (95% Wilson CI) | Correct / 1k NFEs |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for row in comp_table:
            ci = f"{row['accuracy_percent']:.2f} ({row['ci_95_low_percent']:.1f}–{row['ci_95_high_percent']:.1f})"
            lines.append(
                f"| {row['method']} | {row['source']} | {row['sample_count']} | "
                f"{row['mean_total_nfes']:.2f} | {ci} | {row['correct_per_1000_nfes']:.3f} |"
            )
        lines.append("")

    if paired_rows:
        lines += [
            "## 4. Paired Statistical Tests (Exact McNemar & Bonferroni Clopper–Pearson / Bootstrap 95% CIs)",
            "",
            "| Self-Consistency | Matched Baseline | Paired N | Δ Acc (pp) | Bonferroni CP 95% CI (pp) | Bootstrap 95% CI (pp) | SC-Only / Base-Only | McNemar Exact $p$ |",
            "|---|---|---:|---:|---|---|---:|---:|",
        ]
        for p in paired_rows:
            bcp = f"[{p['bonferroni_cp_ci_95_low_percent']:+.2f}, {p['bonferroni_cp_ci_95_high_percent']:+.2f}]"
            boot = f"[{p['bootstrap_ci_95_low_percent']:+.2f}, {p['bootstrap_ci_95_high_percent']:+.2f}]"
            lines.append(
                f"| {p['sc_method']} ({p['sc_accuracy_percent']:.1f}%) | {p['baseline_method']} ({p['baseline_accuracy_percent']:.1f}%) | "
                f"{p['paired_questions']} | {p['delta_sc_minus_baseline_percent']:+.2f} | {bcp} | {boot} | "
                f"{p['sc_only_correct']} / {p['baseline_only_correct']} | {p['mcnemar_exact_p']:.4g} |"
            )
        lines.append("")
    else:
        lines += [
            "## 4. Paired Statistical Tests",
            "",
            "Saved per-question baseline CSVs were not attached for this run; supply `--e0-results`, `--e1-results`, and `--oracle-results` to compute paired exact McNemar tests and Bonferroni Clopper–Pearson / bootstrap 95% CIs.",
            "",
        ]

    if gumbel_profile:
        lines += [
            "## 5. Float64 Gumbel Sampling Memory Profile",
            "",
            f"- Device: `{gumbel_profile.get('device')}` | `max_masks={gumbel_profile.get('max_masks')}` | `vocab_size={gumbel_profile.get('vocab_size')}`",
            f"- Analytical `float32` logits/probs working set: **{gumbel_profile.get('analytical_float32_working_mib', 0.0):.1f} MiB**",
            f"- Analytical `float64` Gumbel sampling working set: **{gumbel_profile.get('analytical_float64_gumbel_mib', 0.0):.1f} MiB**",
            f"- Measured peak memory delta: **{gumbel_profile.get('measured_peak_delta_mib', 0.0):.1f} MiB**",
            "",
        ]

    if join_audit and join_audit.get("sources"):
        lines += ["## 6. Baseline Join Verification Audit", ""]
        for name, info in join_audit["sources"].items():
            lines.append(
                f"- `{name}`: `n={info['count']}`, question/reference verified (`{info['path']}`)"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate_self_consistency_report(
    records_by_ex: Dict[str, List[Dict[str, Any]]],
    examples: Sequence[Dict[str, Any]],
    summaries_dir: Path | str,
    *,
    stage: str,
    temperature: float,
    max_k: int = DEFAULT_MAX_K,
    validation_selection: Optional[Dict[str, Any]] = None,
    gumbel_profile: Optional[Dict[str, Any]] = None,
    e0_per_question_path: Optional[Path | str] = None,
    e1_per_question_path: Optional[Path | str] = None,
    oracle_per_question_path: Optional[Path | str] = None,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Compute all tables, verify/join baselines, export CSVs/JSON/figures, and render report.md."""
    out_dir = Path(summaries_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    common = load_shared_protocol()

    per_q_rows, per_c_rows = evaluate_nested_prefixes(records_by_ex, examples, max_k=max_k)
    tables = compute_aggregate_tables(
        per_q_rows, per_c_rows, stage=stage, max_k=max_k, n_boot=n_boot, bootstrap_seed=bootstrap_seed
    )
    joined_baselines, join_audit = verify_and_join_baseline_results(
        examples,
        e0_per_question_path=e0_per_question_path,
        e1_per_question_path=e1_per_question_path,
        oracle_per_question_path=oracle_per_question_path,
        common=common,
    )
    comp_table, paired_rows = compute_compute_matched_comparisons(
        tables["aggregate"],
        per_q_rows,
        joined_baselines,
        n_boot=n_boot,
        bootstrap_seed=bootstrap_seed,
    )

    summary_bundle: Dict[str, Any] = {
        "stage": stage,
        "temperature": float(temperature),
        "max_k": int(max_k),
        "sample_count": len(examples),
        "aggregate": tables["aggregate"],
        "individual_slots": tables["individual_slots"],
        "correct_distribution": tables["correct_distribution"],
        "oracle_vs_voting_paired": tables["oracle_vs_voting_paired"],
        "compute_matched_comparison": comp_table,
        "paired_tests": paired_rows,
        "join_verification": join_audit,
        "gumbel_memory_profile": gumbel_profile,
        "validation_temperature_selection": validation_selection,
    }

    write_csv(out_dir / f"sc_{stage}_per_question.csv", per_q_rows)
    write_csv(out_dir / f"sc_{stage}_per_completion.csv", per_c_rows)
    write_csv(out_dir / f"sc_{stage}_aggregate.csv", tables["aggregate"])
    write_csv(out_dir / f"sc_{stage}_individual_slots.csv", tables["individual_slots"])
    write_csv(out_dir / f"sc_{stage}_correct_count_distribution.csv", tables["correct_distribution"])
    write_csv(out_dir / f"sc_{stage}_compute_matched_comparison.csv", comp_table)
    if paired_rows:
        write_csv(out_dir / f"sc_{stage}_paired_tests.csv", paired_rows)
    if tables["oracle_vs_voting_paired"]:
        write_csv(out_dir / f"sc_{stage}_oracle_vs_voting_paired.csv", tables["oracle_vs_voting_paired"])

    figures = generate_self_consistency_figures(summary_bundle, out_dir / "figures")
    summary_bundle["figures"] = {k: {fmt: str(p) for fmt, p in paths.items()} for k, paths in figures.items()}

    report_md = render_experiment_report(
        summary_bundle,
        stage=stage,
        temperature=temperature,
        validation_selection=validation_selection,
        gumbel_profile=gumbel_profile,
        join_audit=join_audit,
    )
    atomic_write_text(out_dir / "report.md", report_md)
    atomic_write_json(out_dir / f"sc_{stage}_summary.json", summary_bundle, allow_nan=False)
    atomic_write_json(out_dir / "summary.json", summary_bundle, allow_nan=False)

    return {
        "per_question_rows": per_q_rows,
        "per_completion_rows": per_c_rows,
        "summary": summary_bundle,
        "figures": figures,
        "report_path": out_dir / "report.md",
        "summaries_dir": out_dir,
    }
