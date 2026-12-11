"""Compute-Matched Non-Search Stochastic Self-Consistency Baseline for GSM8K.

Reuses the shared frozen protocol, LLaDA checkpoint loading, two-shot prompt
construction, confidence-based masked decoding schedule (`decode_states_batch_e0`),
termination/normalization (`decode_output`, `score_answer`), cooperative varlen
batching, and shared oracle majority voting (`majority_vote_candidates`).

Each completion `(row_id, k)` runs with an isolated per-completion
`torch.Generator` seeded from `completion_seed(row_id, k)` so trajectories are
reproducible across batching, interruption, and resumption.
"""

from contextlib import nullcontext
import gc
import json
import math
import os
from pathlib import Path
import tracemalloc
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple
import yaml

import torch

from dlm_project.decoding.common import commit_from_logits
from dlm_project.experiments.artifacts import (
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
)
from dlm_project.experiments.manifests import digest
from dlm_project.experiments.resources import (
    _ForwardProbe,
    finish_reporting,
    profiled_stage,
    record_batch,
    record_completed,
    record_prepared,
    source_fingerprint,
    synchronize,
)
from dlm_project.experiments.sweep_report import write_csv
from dlm_project.models.profiles import get_profile
from dlm_project.paths import PROJECT_ROOT
from dlm_project.tasks.gsm8k.e0_tokens import resolve_termination_tokens
from dlm_project.tasks.gsm8k.experiment_0 import (
    SELECTION_RULES,
    _compact_event,
    decode_states_batch_e0,
    load_model as _load_model,
    prepare as prepare_e0,
)
from dlm_project.tasks.gsm8k.experiment_protocol import (
    E2_EVALUATION_COUNT,
    EXTENDED_TEST_COUNT,
    PROTOCOL_VERSION,
    STAGE_COUNTS,
    example_seed,
    get_e2_manifest,
    get_extended_manifest,
    get_manifest,
    load_shared_protocol,
    select_examples,
)
from dlm_project.tasks.gsm8k.self_consistency_analysis import (
    DEFAULT_MAX_K,
    evaluate_nested_prefixes,
    generate_self_consistency_report,
)

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs/gsm8k/self_consistency.yaml"
DEFAULT_NUM_COMPLETIONS = DEFAULT_MAX_K
DEFAULT_VALIDATION_TEMPERATURES: Tuple[float, ...] = (0.5, 0.7, 1.0)
METHOD_NAME = "confidence"
MIB = 1024.0 ** 2


def completion_seed(row_id: int, completion_index: int, base_seed: int = 1) -> int:
    """Return a deterministic collision-free seed for `(row_id, completion_index)`.

    `example_seed(row_id, base_seed)` steps by `5 * row_id`, so completion
    offsets `k in {0, 1, 2, 3}` (up to `4`) are guaranteed distinct across all
    questions and completion slots.
    """
    if type(completion_index) is not int or completion_index < 0:
        raise ValueError("completion_index must be a nonnegative integer.")
    if completion_index >= 5:
        return int(digest({"row_id": int(row_id), "k": int(completion_index), "base_seed": int(base_seed)})[:15], 16) % (2**63)
    return (example_seed(row_id, base_seed) + completion_index) % (2**63)


def format_temperature_tag(temperature: float) -> str:
    """Format a temperature float into a stable directory-safe identifier."""
    temp = float(temperature)
    text = f"{temp:g}"
    if "." not in text and "e" not in text and "E" not in text:
        text = f"{text}.0"
    return "T" + text.replace(".", "_").replace("-", "neg")


def load_self_consistency_config(path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load the self-consistency experiment YAML config."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        return {
            "evaluation": {
                "validation_split": "combined_70",
                "validation_temperatures": list(DEFAULT_VALIDATION_TEMPERATURES),
                "num_completions": DEFAULT_NUM_COMPLETIONS,
                "batch_size": 4,
                "compact_trace": True,
            },
            "experiment_root": "results",
            "experiment_timezone": "America/Los_Angeles",
        }
    loaded = yaml.safe_load(cfg_path.read_text())
    if not isinstance(loaded, dict):
        raise ValueError(f"Self-consistency config at {cfg_path} must be a YAML mapping.")
    return loaded


def load_validation_selection(path: Path | str) -> Dict[str, Any]:
    """Load and validate a frozen validation temperature selection artifact."""
    sel_path = Path(path)
    if not sel_path.is_file():
        raise ValueError(f"Validation temperature selection file not found: {sel_path}")
    data = json.loads(sel_path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Validation temperature selection file must contain a JSON object.")
    if data.get("status") != "frozen":
        raise ValueError("Validation temperature selection must have status == 'frozen'.")
    if data.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError(
            f"Validation selection protocol {data.get('protocol_version')!r} != {PROTOCOL_VERSION!r}."
        )
    temp = data.get("selected_temperature")
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or temp < 0:
        raise ValueError(f"Invalid selected_temperature in {sel_path}: {temp!r}")
    return data


def _resolve_temperature(
    *,
    stage: str,
    temperature: Optional[float],
    selection_file: Optional[Path | str],
) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
    selection_meta: Optional[Dict[str, Any]] = None
    if selection_file is not None:
        selection_meta = load_validation_selection(selection_file)
        frozen_t = float(selection_meta["selected_temperature"])
        if temperature is not None and not math.isclose(float(temperature), frozen_t, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"Requested temperature {temperature} conflicts with frozen validation "
                f"selection {frozen_t} in {selection_file}."
            )
        return frozen_t, selection_meta
    if temperature is not None:
        temp = float(temperature)
        if isinstance(temperature, bool) or not math.isfinite(temp) or temp < 0:
            raise ValueError("temperature must be finite and nonnegative.")
        return temp, None
    if stage == "test":
        raise ValueError(
            "Test stage requires a frozen temperature via `selection_file` or an explicit `temperature`."
        )
    return None, None


def context(
    stage: str = "test",
    *,
    validation_split: str = "combined_70",
    temperature: Optional[float] = None,
    selection_file: Optional[Path | str] = None,
    num_completions: int = DEFAULT_NUM_COMPLETIONS,
    num_samples: Optional[int] = None,
    sample_slice: Optional[Tuple[int, int]] = None,
    config_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Create and validate execution context for Stochastic Self-Consistency."""
    common = load_shared_protocol()
    sc_config = load_self_consistency_config(config_path)

    if stage in ("eval", "evaluation", "validation"):
        norm_stage = "evaluation"
    elif stage in ("dev", "test"):
        norm_stage = stage
    else:
        raise ValueError("Stage must be dev, eval/evaluation/validation, or test.")

    if type(num_completions) is not int or num_completions < 1:
        raise ValueError("num_completions must be a positive integer.")

    resolved_temp, selection_meta = _resolve_temperature(
        stage=norm_stage,
        temperature=temperature,
        selection_file=selection_file,
    )

    if norm_stage == "dev":
        manifest = get_manifest(common=common)
        examples = select_examples(manifest, "dev", expected_count=STAGE_COUNTS["dev"])
        split_name = "dev_5"
    elif norm_stage == "evaluation":
        if validation_split == "combined_70":
            manifest = get_e2_manifest(common=common, eval_count=E2_EVALUATION_COUNT)
            examples = select_examples(manifest, "evaluation", expected_count=E2_EVALUATION_COUNT)
        elif validation_split == "canonical_20":
            manifest = get_manifest(common=common)
            examples = select_examples(manifest, "evaluation", expected_count=STAGE_COUNTS["evaluation"])
        elif validation_split == "extended_50":
            manifest = get_e2_manifest(common=common, eval_count=E2_EVALUATION_COUNT)
            examples = select_examples(manifest, "evaluation", expected_count=E2_EVALUATION_COUNT)[
                STAGE_COUNTS["evaluation"]:
            ]
        else:
            raise ValueError("validation_split must be 'combined_70', 'canonical_20', or 'extended_50'.")
        split_name = validation_split
    else:
        manifest = get_extended_manifest(common=common, test_count=EXTENDED_TEST_COUNT)
        examples = select_examples(manifest, "test", expected_count=EXTENDED_TEST_COUNT)
        split_name = "test_500"

    limit = len(examples)
    if sample_slice is not None:
        if (
            not isinstance(sample_slice, (tuple, list))
            or len(sample_slice) != 2
            or any(type(v) is not int for v in sample_slice)
            or not 0 <= sample_slice[0] < sample_slice[1] <= limit
        ):
            raise ValueError(f"sample_slice for stage {stage!r} must satisfy 0 <= start < end <= {limit}.")
        examples = examples[sample_slice[0]:sample_slice[1]]

    if num_samples is not None:
        if type(num_samples) is not int or not 1 <= num_samples <= len(examples):
            raise ValueError(f"num_samples for stage {stage!r} must be in [1, {len(examples)}].")
        examples = examples[:num_samples]

    if not examples:
        raise ValueError(f"No examples selected for stage {stage!r}.")

    return {
        "protocol_version": PROTOCOL_VERSION,
        "experiment": "self_consistency_e0",
        "stage": stage,
        "norm_stage": norm_stage,
        "validation_split": split_name,
        "methods": [METHOD_NAME],
        "budgets": [0],
        "max_depth": 0,
        "num_candidates": num_completions,
        "num_completions": num_completions,
        "temperature": resolved_temp,
        "validation_selection": selection_meta,
        "selection_rule": SELECTION_RULES[METHOD_NAME],
        "reward_mode": "none",
        "common": common,
        "sc_config": sc_config,
        "manifest": manifest["dataset"],
        "manifest_hash": digest(manifest),
        "prompt_template_hash": digest(common["prompt"]["template"]),
        "examples": examples,
        "setup": {},
    }


def load_model(ctx: Optional[Dict[str, Any]] = None, *, model_path=None, device: str = "cuda", local_files_only: bool = False):
    """Load the pinned LLaDA checkpoint reusing `experiment_0.load_model`."""
    return _load_model(ctx, model_path=model_path, device=device, local_files_only=local_files_only)


def prepare(wrapper, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Tokenize and validate prompts once per question using `experiment_0.prepare`."""
    return prepare_e0(wrapper, ctx)


def _infer_vocab_size(wrapper, prepared_sample: Optional[Dict[str, Any]] = None) -> int:
    cfg = getattr(wrapper.model, "config", None)
    vocab = getattr(cfg, "vocab_size", None)
    if isinstance(vocab, int) and vocab >= 2:
        return vocab
    if prepared_sample is not None:
        with torch.inference_mode():
            out = wrapper.model(prepared_sample["ids"])
            return int(out.logits.shape[-1])
    raise ValueError("Unable to determine model vocabulary size for Gumbel memory profiling.")


def profile_gumbel_sampling_memory(
    wrapper,
    ctx: Dict[str, Any],
    prepared_sample: Optional[Dict[str, Any]] = None,
    *,
    temperature: float = 0.7,
    batch_size: int = 4,
) -> Dict[str, Any]:
    """Profile float64 Gumbel sampling memory vs deterministic confidence decoding.

    Inside `decode_states_batch_e0`, `commit_from_logits` runs one sequence at a
    time inside the batch loop, so peak `float64` Gumbel memory scales with
    `(1, max_masks, vocab_size)` rather than multiplying by `batch_size`.
    """
    gen_length = int(ctx["common"]["generation"]["gen_length"])
    vocab_size = _infer_vocab_size(wrapper, prepared_sample)
    max_masks = gen_length
    if hasattr(wrapper.model, "parameters"):
        params = list(wrapper.model.parameters())
        device = params[0].device if params else torch.device(getattr(wrapper, "device", "cpu"))
    else:
        device = torch.device(getattr(wrapper, "device", "cpu"))

    # Analytical working sets inside `commit_from_logits`:
    # - float32 path: local + probabilities + shifted (+ exp/scores) ~ 3 * M * V * 4 bytes
    # - float64 Gumbel: logits_f64 + noise_f64 + gumbel_f64 + output_f64 ~ 4 * M * V * 8 bytes
    float32_bytes = 3 * max_masks * vocab_size * 4
    float64_gumbel_bytes = 4 * max_masks * vocab_size * 8

    # Measure empirical step delta cleanly on a single synthetic logits tensor of
    # shape [prompt_probe + max_masks, vocab_size] matching the worst-case step 0.
    prompt_probe = 1
    logits = torch.randn(prompt_probe + max_masks, vocab_size, dtype=torch.bfloat16, device=device)
    state_t0 = torch.full((1, prompt_probe + max_masks), wrapper.mask_id, dtype=torch.long, device=device)
    state_tg = state_t0.clone()
    positions = torch.arange(prompt_probe, prompt_probe + max_masks, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(2026)

    def _measure_commit(state: torch.Tensor, temp: float, gen: Optional[torch.Generator]) -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            base_alloc = torch.cuda.memory_allocated(device)
            commit_from_logits(
                state, logits, prompt_probe, wrapper.mask_id, positions, 1,
                selection_rule=SELECTION_RULES[METHOD_NAME], temperature=temp, generator=gen,
            )
            torch.cuda.synchronize(device)
            peak_alloc = torch.cuda.max_memory_allocated(device)
            return max(0.0, (peak_alloc - base_alloc) / MIB)
        tracemalloc.start()
        try:
            commit_from_logits(
                state, logits, prompt_probe, wrapper.mask_id, positions, 1,
                selection_rule=SELECTION_RULES[METHOD_NAME], temperature=temp, generator=gen,
            )
            _, peak_bytes = tracemalloc.get_traced_memory()
            return peak_bytes / MIB
        finally:
            tracemalloc.stop()

    with torch.inference_mode():
        t0_peak_mib = _measure_commit(state_t0, 0.0, None)
        tg_peak_mib = _measure_commit(state_tg, float(temperature), generator)

    del logits, state_t0, state_tg, positions, generator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    compact_event_bytes = len(json.dumps({
        "stage": "commit", "step": 0, "model_calls": 1, "output_position": 0, "token_id": 1234,
        "token_probability": 0.5, "selection_score": 0.5, "masked_count": 256,
        "mean_token_entropy": 0.5, "mean_confidence_margin": 0.4, "remaining_masks": 255,
    })) + 1
    return {
        "device": str(device),
        "dtype": str(ctx["common"]["model"]["dtype"]),
        "batch_size": int(batch_size),
        "commit_loop_granularity": "per_sequence_serial_within_batch",
        "max_masks": int(max_masks),
        "vocab_size": int(vocab_size),
        "temperature_profiled": float(temperature),
        "analytical_float32_working_mib": float32_bytes / MIB,
        "analytical_float64_gumbel_mib": float64_gumbel_bytes / MIB,
        "measured_t0_peak_mib": t0_peak_mib,
        "measured_gumbel_peak_mib": tg_peak_mib,
        "measured_peak_delta_mib": max(0.0, tg_peak_mib - t0_peak_mib),
        "estimated_compact_trace_kib_per_completion": (compact_event_bytes * max_masks) / 1024.0,
    }


def _question_dir(temp_dir: Path, ex_id: str) -> Path:
    return Path(temp_dir) / METHOD_NAME / ex_id


def _completion_paths(q_dir: Path, completion_index: int) -> Dict[str, Path]:
    return {
        "trace": q_dir / "traces" / f"c{completion_index}.jsonl",
        "completion": q_dir / "completions" / f"c{completion_index}.json",
        "marker": q_dir / f"complete_c{completion_index}.json",
    }


def is_completion_complete(
    temp_dir: Path,
    ex_id: str,
    completion_index: int,
    *,
    expected_seed: Optional[int] = None,
    expected_temperature: Optional[float] = None,
) -> bool:
    """Verify marker, completion JSON, and trace JSONL agree and are intact."""
    q_dir = _question_dir(temp_dir, ex_id)
    paths = _completion_paths(q_dir, completion_index)
    try:
        marker = json.loads(paths["marker"].read_text())
        if marker.get("example_id") != ex_id or int(marker.get("completion_index", -1)) != completion_index:
            return False
        if expected_seed is not None and int(marker.get("seed", -1)) != int(expected_seed):
            return False
        if expected_temperature is not None and not math.isclose(
            float(marker["temperature"]), float(expected_temperature), rel_tol=0.0, abs_tol=1e-9
        ):
            return False

        record = json.loads(paths["completion"].read_text())
        if (
            record.get("example_id") != ex_id
            or int(record.get("completion_index", -1)) != completion_index
            or not record.get("token_ids")
            or not isinstance(record.get("exact_match"), bool)
            or not isinstance(record.get("parse_success"), bool)
            or record.get("completion_nfes") is None
            or int(record["completion_nfes"]) <= 0
        ):
            return False
        if expected_seed is not None and int(record.get("seed", -1)) != int(expected_seed):
            return False
        if expected_temperature is not None and not math.isclose(
            float(record["temperature"]), float(expected_temperature), rel_tol=0.0, abs_tol=1e-9
        ):
            return False
        if marker.get("completion_digest") and marker["completion_digest"] != digest(record):
            return False
        score = record.get("score")
        if (
            not isinstance(score, dict)
            or score.get("predicted_answer") != record.get("predicted_answer")
            or bool(score.get("exact_match")) != bool(record.get("exact_match"))
            or bool(score.get("parse_success")) != bool(record.get("parse_success"))
        ):
            return False

        trace_lines = [line for line in paths["trace"].read_text().splitlines() if line.strip()]
        if not trace_lines:
            return False
        for line in trace_lines:
            if not isinstance(json.loads(line), dict):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _cleanup_stale_temps(root: Path) -> None:
    if not root.exists():
        return
    for tmp in root.rglob(".tmp_*"):
        if tmp.is_file():
            tmp.unlink(missing_ok=True)


def _export_completion_atomic(
    wrapper,
    prepared_item: Dict[str, Any],
    completion,
    decoded: Dict[str, Any],
    score: Dict[str, Any],
    comp_time: float,
    ctx: Dict[str, Any],
    temperature: float,
    temp_dir: Path,
) -> Dict[str, Any]:
    """Persist one completion atomically, writing its completion marker LAST."""
    ex = prepared_item["example"]
    ex_id = ex["example_id"]
    k = int(prepared_item["completion_index"])
    seed = int(prepared_item["seed"])
    q_dir = _question_dir(temp_dir, ex_id)
    q_dir.mkdir(parents=True, exist_ok=True)
    paths = _completion_paths(q_dir, k)

    # Remove any prior marker before updating payload files so a crash mid-write
    # never leaves a stale completion marker pointing to mismatched files.
    paths["marker"].unlink(missing_ok=True)

    prompt_path = q_dir / "prompt.json"
    if not prompt_path.exists():
        prompt_record = {key: val for key, val in prepared_item.items() if key not in ("ids", "completion_index", "seed")}
        prompt_record.update(mask_id=wrapper.mask_id, gen_length=ctx["common"]["generation"]["gen_length"])
        atomic_write_json(prompt_path, prompt_record, allow_nan=False)

    events = [_compact_event(e) for e in getattr(completion, "trace", [])]
    atomic_write_jsonl(paths["trace"], events, allow_nan=False)

    comp_nfes = int(getattr(completion, "model_calls", ctx["common"]["generation"]["gen_length"]))
    token_ids = completion.token_ids[0, len(prepared_item["prompt_ids"]):].tolist()
    record: Dict[str, Any] = {
        "example_id": ex_id,
        "row_id": int(ex["row_id"]),
        "completion_index": k,
        "completion_slot": k + 1,
        "seed": seed,
        "temperature": float(temperature),
        "method": METHOD_NAME,
        "selection_rule": SELECTION_RULES[METHOD_NAME],
        "reference_solution": ex["reference_solution"],
        "reference_answer": score["reference_answer"],
        "predicted_answer": score["predicted_answer"],
        "exact_match": bool(score["exact_match"]),
        "parse_success": bool(score["parse_success"]),
        "scoring_text": decoded["scoring_text"],
        "raw_output": decoded["raw_output"],
        "first_terminator_position": decoded["first_terminator_position"],
        "completion_nfes": comp_nfes,
        "completion_wall_seconds": float(comp_time),
        "token_ids": token_ids,
        "score": score,
        "trace_file": str(paths["trace"].relative_to(temp_dir)),
    }
    atomic_write_json(paths["completion"], record, allow_nan=False)

    marker = {
        "example_id": ex_id,
        "completion_index": k,
        "seed": seed,
        "temperature": float(temperature),
        "completion_digest": digest(record),
    }
    atomic_write_json(paths["marker"], marker, allow_nan=False)

    sym = "✓" if record["exact_match"] else "✗"
    print(
        f"  [{sym} SC T={temperature:g} c{k}] Q: {ex_id:<10} | "
        f"Pred: {record['predicted_answer']!r:<10} | Ref: {record['reference_answer']!r:<10} | "
        f"Match: {str(record['exact_match']):<5} | NFEs: {comp_nfes} | Time: {comp_time:.1f}s",
        flush=True,
    )
    return record


def _load_existing_ledger_rows(ledger_path: Path) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Read raw_completions.jsonl tolerating a torn trailing line and keeping last valid entry."""
    rows: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not ledger_path.is_file():
        return rows
    for raw in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and "example_id" in obj and "completion_index" in obj:
            key = (str(obj["example_id"]), int(obj["completion_index"]))
            rows[key] = obj
    return rows


def reconcile_completion_ledger(
    temp_dir: Path,
    examples: Sequence[Dict[str, Any]],
    *,
    temperature: float,
    num_completions: int,
    base_seed: int = 1,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Reconcile validated completion markers with `raw_completions.jsonl`.

    - Drops incomplete or corrupted completion artifacts (missing `complete_c{k}.json`,
      mismatched seed/temperature, torn trace, or invalid completion JSON).
    - Deduplicates by `(example_id, completion_index)`.
    - Rewrites `raw_completions.jsonl` atomically so crashed partial appends or
      duplicates never persist across resumes.
    """
    temp_dir = Path(temp_dir)
    _cleanup_stale_temps(temp_dir)
    ledger_path = temp_dir / "raw_completions.jsonl"
    _ = _load_existing_ledger_rows(ledger_path)

    validated: Dict[str, Dict[int, Dict[str, Any]]] = {ex["example_id"]: {} for ex in examples}
    ordered_records: List[Dict[str, Any]] = []

    for ex in examples:
        ex_id = ex["example_id"]
        q_dir = _question_dir(temp_dir, ex_id)
        for k in range(num_completions):
            exp_seed = completion_seed(ex["row_id"], k, base_seed)
            if is_completion_complete(
                temp_dir,
                ex_id,
                k,
                expected_seed=exp_seed,
                expected_temperature=temperature,
            ):
                rec = json.loads(_completion_paths(q_dir, k)["completion"].read_text())
                validated[ex_id][k] = rec
                ordered_records.append(rec)
            else:
                # Clear stale completion marker or partial temp files for unvalidated slot.
                _completion_paths(q_dir, k)["marker"].unlink(missing_ok=True)

        if len(validated[ex_id]) == num_completions:
            ordered_list = [validated[ex_id][i] for i in range(num_completions)]
            q_pq, _ = evaluate_nested_prefixes({ex_id: ordered_list}, [ex], max_k=num_completions)
            atomic_write_json(
                q_dir / "question_summary.json",
                {
                    "example_id": ex_id,
                    "row_id": int(ex["row_id"]),
                    "temperature": float(temperature),
                    "num_completions": int(num_completions),
                    "prefix_evaluations": q_pq,
                },
                allow_nan=False,
            )

    if temp_dir.exists() or ordered_records:
        temp_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_jsonl(ledger_path, ordered_records, allow_nan=False)

    return validated


def load_completion_ledger(
    temp_dir: Path | str,
    examples: Sequence[Dict[str, Any]],
    *,
    num_completions: int = DEFAULT_NUM_COMPLETIONS,
    expected_temperature: Optional[float] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load deduplicated completion records per example from validated disk artifacts or ledger."""
    tdir = Path(temp_dir)
    ledger_rows = _load_existing_ledger_rows(tdir / "raw_completions.jsonl")
    records_by_ex: Dict[str, List[Dict[str, Any]]] = {}

    for ex in examples:
        ex_id = ex["example_id"]
        q_dir = _question_dir(tdir, ex_id)
        per_k: List[Dict[str, Any]] = []
        for k in range(num_completions):
            comp_file = _completion_paths(q_dir, k)["completion"]
            if is_completion_complete(tdir, ex_id, k, expected_temperature=expected_temperature):
                per_k.append(json.loads(comp_file.read_text()))
            elif (ex_id, k) in ledger_rows:
                row = ledger_rows[(ex_id, k)]
                if expected_temperature is not None and not math.isclose(
                    float(row["temperature"]), float(expected_temperature), rel_tol=0.0, abs_tol=1e-9
                ):
                    raise ValueError(
                        f"Ledger entry for {(ex_id, k)} has temperature {row['temperature']} != {expected_temperature}."
                    )
                per_k.append(row)
        if len(per_k) != num_completions:
            raise ValueError(
                f"Expected {num_completions} completed records for {ex_id} in {tdir}, found {len(per_k)}."
            )
        records_by_ex[ex_id] = per_k
    return records_by_ex


def sc_resume_signature(
    ctx: Dict[str, Any],
    prepared: Sequence[Dict[str, Any]],
    temperature: float,
    num_completions: int,
) -> Dict[str, Any]:
    """Build deterministic resume signature matching E0/E1 verification semantics."""
    model = dict(ctx.get("model", {}))
    if model.get("repo_id") and model.get("revision"):
        model.pop("model_path", None)
    settings = {
        "protocol": ctx["protocol_version"],
        "experiment": "self_consistency_e0",
        "model": model,
        "common": ctx["common"],
        "method": METHOD_NAME,
        "temperature": float(temperature),
        "num_completions": int(num_completions),
        "compact_trace": bool(ctx["sc_config"].get("evaluation", {}).get("compact_trace", True)),
        "source_fingerprint": source_fingerprint(),
    }
    return {
        "settings_hash": digest(settings),
        "settings": settings,
        "examples": [
            {
                "example_id": p["example"]["example_id"],
                "identity_hash": digest({
                    "example": p["example"],
                    "prompt_ids": p["prompt_ids"],
                    "seeds": [
                        completion_seed(p["example"]["row_id"], k, ctx["common"]["decoding"]["seed"])
                        for k in range(num_completions)
                    ],
                }),
            }
            for p in prepared
        ],
    }


def validate_sc_resume(
    output_dir: Path,
    stage: str,
    temp_tag: str,
    signature: Dict[str, Any],
    resume: bool,
) -> None:
    """Permit identical runs or frozen-prefix extensions; reject tampered settings."""
    manifest_path = Path(output_dir) / "summaries" / f"run_manifest_{stage}_{temp_tag}.json"
    temp_dir = Path(output_dir) / stage / temp_tag
    if not manifest_path.exists():
        if temp_dir.exists() and (any(temp_dir.rglob("complete_c*.json")) or (temp_dir / "raw_completions.jsonl").exists()):
            raise ValueError(
                "Existing self-consistency artifacts have no validated run manifest. Use a new output directory."
            )
        return

    try:
        old = json.loads(manifest_path.read_text())["resume_signature"]
    except (OSError, ValueError, KeyError) as error:
        raise ValueError("Invalid self-consistency run manifest. Use a new output directory.") from error

    if old["settings_hash"] != signature["settings_hash"]:
        raise ValueError(
            "Resume configuration differs (model, protocol, temperature, or completion count). "
            "Use a new output directory."
        )
    previous, current = old["examples"], signature["examples"]
    if len(current) < len(previous) or current[:len(previous)] != previous:
        raise ValueError("Resume samples are not an identical frozen prefix extension. Use a new output directory.")
    if not resume:
        # Caller requested fresh computation with compatible settings; remove prior markers safely.
        for marker in temp_dir.rglob("complete_c*.json"):
            marker.unlink(missing_ok=True)


def _flush_ledger_and_partial_csvs(
    validated: Dict[str, Dict[int, Dict[str, Any]]],
    prepared: Sequence[Dict[str, Any]],
    *,
    temp_dir: Path,
    summaries_dir: Path,
    output_dir: Path,
    stage: str,
    temp_tag: str,
    num_completions: int,
    manifest_data: Dict[str, Any],
) -> None:
    ordered_records: List[Dict[str, Any]] = []
    completed_examples: List[Dict[str, Any]] = []
    completed_records_by_ex: Dict[str, List[Dict[str, Any]]] = {}

    for item in prepared:
        ex = item["example"]
        ex_id = ex["example_id"]
        ex_map = validated[ex_id]
        for k in range(num_completions):
            if k in ex_map:
                ordered_records.append(ex_map[k])
        if len(ex_map) == num_completions:
            completed_examples.append(ex)
            completed_records_by_ex[ex_id] = [ex_map[k] for k in range(num_completions)]

    atomic_write_jsonl(temp_dir / "raw_completions.jsonl", ordered_records, allow_nan=False)

    if completed_examples:
        per_q_rows, per_c_rows = evaluate_nested_prefixes(
            completed_records_by_ex, completed_examples, max_k=num_completions
        )
        write_csv(summaries_dir / f"sc_{stage}_per_question.csv", per_q_rows)
        write_csv(summaries_dir / f"sc_{stage}_per_completion.csv", per_c_rows)

    manifest_data["completed_completions"] = len(ordered_records)
    manifest_data["completed_questions"] = len(completed_examples)
    atomic_write_json(output_dir / "run_manifest.json", manifest_data, allow_nan=False)
    atomic_write_json(summaries_dir / f"run_manifest_{stage}_{temp_tag}.json", manifest_data, allow_nan=False)


def _records_to_resource_rows(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "example_id": r["example_id"],
            "method": METHOD_NAME,
            "search_budget": 0,
            "completion_index": r["completion_index"],
        }
        for r in records
    ]


@profiled_stage
def run_temperature_stage(
    wrapper,
    ctx: Dict[str, Any],
    output_dir: Path | str,
    *,
    temperature: Optional[float] = None,
    num_completions: Optional[int] = None,
    batch_size: int = 4,
    resume: bool = True,
    compact_trace: bool = True,
    profile_resources: bool = False,
    profile_gumbel_memory: bool = True,
    e0_per_question_path: Optional[Path | str] = None,
    e1_per_question_path: Optional[Path | str] = None,
    oracle_per_question_path: Optional[Path | str] = None,
    write_full_report: bool = True,
    methods: Sequence[str] = (METHOD_NAME,),
    budgets: Sequence[int] = (0,),
) -> Dict[str, Any]:
    """Run stochastic decoding + self-consistency at one temperature with atomic resume."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    resolved_temp = float(temperature if temperature is not None else ctx.get("temperature"))
    if math.isnan(resolved_temp) or resolved_temp < 0:
        raise ValueError("A finite nonnegative temperature must be supplied.")
    resolved_k = int(num_completions if num_completions is not None else ctx.get("num_completions", DEFAULT_NUM_COMPLETIONS))
    if resolved_k < 1:
        raise ValueError("num_completions must be >= 1.")

    out_dir = Path(output_dir)
    stage = str(ctx["stage"])
    temp_tag = format_temperature_tag(resolved_temp)
    temp_dir = out_dir / stage / temp_tag
    summaries_dir = out_dir / "summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    prepared = prepare(wrapper, ctx)
    record_prepared(prepared)

    signature = sc_resume_signature(ctx, prepared, resolved_temp, resolved_k)
    validate_sc_resume(out_dir, stage, temp_tag, signature, resume)

    gumbel_profile = None
    if profile_gumbel_memory and prepared:
        gumbel_profile = profile_gumbel_sampling_memory(
            wrapper,
            ctx,
            prepared[0],
            temperature=resolved_temp if resolved_temp > 0 else 0.7,
            batch_size=batch_size,
        )

    base_seed = int(ctx["common"]["decoding"]["seed"])
    examples = [item["example"] for item in prepared]

    validated = reconcile_completion_ledger(
        temp_dir,
        examples,
        temperature=resolved_temp,
        num_completions=resolved_k,
        base_seed=base_seed,
    ) if resume else {ex["example_id"]: {} for ex in examples}

    effective_config = {
        **{k: v for k, v in ctx.items() if k != "examples"},
        "temperature": resolved_temp,
        "temperature_tag": temp_tag,
        "num_completions": resolved_k,
        "batch_size": int(batch_size),
        "compact_trace": bool(compact_trace),
        "example_ids": [ex["example_id"] for ex in examples],
        "gumbel_memory_profile": gumbel_profile,
        "provenance": {
            "model": ctx.get("model", wrapper.identity),
            "termination": ctx.get("termination"),
            "code_identity_checked": True,
        },
    }
    atomic_write_json(out_dir / "config.json", effective_config, allow_nan=False)

    manifest_data: Dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "experiment": "self_consistency_e0",
        "stage": stage,
        "temperature": resolved_temp,
        "temperature_tag": temp_tag,
        "num_completions": resolved_k,
        "batch_size": int(batch_size),
        "sample_count": len(prepared),
        "total_target_completions": len(prepared) * resolved_k,
        "examples": [ex["example_id"] for ex in examples],
        "model": ctx.get("model", {}),
        "status": "in_progress",
        "resume_signature": signature,
        "gumbel_memory_profile": gumbel_profile,
    }
    atomic_write_json(out_dir / "run_manifest.json", manifest_data, allow_nan=False)
    atomic_write_json(summaries_dir / f"run_manifest_{stage}_{temp_tag}.json", manifest_data, allow_nan=False)

    # Queue only missing (question, completion_index) pairs in question-major order so
    # fresh batches keep all K completions of one question together (zero prompt padding).
    pending_tasks: List[Dict[str, Any]] = []
    cached_for_resources: Dict[str, List[Dict[str, Any]]] = {}
    for item in prepared:
        ex = item["example"]
        ex_id = ex["example_id"]
        if len(validated[ex_id]) == resolved_k:
            cached_for_resources[ex_id] = [validated[ex_id][k] for k in range(resolved_k)]
        for k in range(resolved_k):
            if k in validated[ex_id]:
                continue
            pending_tasks.append({
                **item,
                "completion_index": k,
                "seed": completion_seed(ex["row_id"], k, base_seed),
            })

    total_tasks = len(prepared) * resolved_k
    done_before = total_tasks - len(pending_tasks)
    print(
        f"\n[SC Stage={stage} | {temp_tag} | N={len(prepared)} x K={resolved_k} = {total_tasks}] "
        f"Cached completions: {done_before} | Pending: {len(pending_tasks)} | Batch size: {batch_size}",
        flush=True,
    )

    for start in range(0, len(pending_tasks), batch_size):
        chunk = pending_tasks[start : start + batch_size]
        desc = ", ".join(f"{t['example']['example_id']}:c{t['completion_index']}" for t in chunk)
        print(
            f"\n[Batch {start + 1}-{start + len(chunk)}/{len(pending_tasks)} pending] Running: {desc}",
            flush=True,
        )
        record_batch(chunk, cached_for_resources if start == 0 else {}, METHOD_NAME)

        decoded_batch = decode_states_batch_e0(
            wrapper,
            chunk,
            ctx,
            METHOD_NAME,
            temperature=resolved_temp,
            compact_trace=compact_trace,
        )

        newly_completed_records: List[Dict[str, Any]] = []
        for task_item, completion, decoded, score, comp_time in decoded_batch:
            rec = _export_completion_atomic(
                wrapper,
                task_item,
                completion,
                decoded,
                score,
                comp_time,
                ctx,
                resolved_temp,
                temp_dir,
            )
            ex_id = rec["example_id"]
            k = rec["completion_index"]
            validated[ex_id][k] = rec
            newly_completed_records.append(rec)
            if len(validated[ex_id]) == resolved_k:
                q_dir = _question_dir(temp_dir, ex_id)
                ordered_list = [validated[ex_id][i] for i in range(resolved_k)]
                q_pq, _ = evaluate_nested_prefixes({ex_id: ordered_list}, [task_item["example"]], max_k=resolved_k)
                atomic_write_json(
                    q_dir / "question_summary.json",
                    {
                        "example_id": ex_id,
                        "row_id": int(task_item["example"]["row_id"]),
                        "temperature": resolved_temp,
                        "num_completions": resolved_k,
                        "prefix_evaluations": q_pq,
                    },
                    allow_nan=False,
                )

        ready_res_rows = [
            row
            for rec in newly_completed_records
            if len(validated[rec["example_id"]]) == resolved_k
            for row in _records_to_resource_rows([rec])
        ]
        if ready_res_rows:
            record_completed(ready_res_rows)

        _flush_ledger_and_partial_csvs(
            validated,
            prepared,
            temp_dir=temp_dir,
            summaries_dir=summaries_dir,
            output_dir=out_dir,
            stage=stage,
            temp_tag=temp_tag,
            num_completions=resolved_k,
            manifest_data=manifest_data,
        )

        del decoded_batch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if cached_for_resources and not pending_tasks:
        record_batch([], cached_for_resources, METHOD_NAME)

    records_by_ex = {
        ex["example_id"]: [validated[ex["example_id"]][k] for k in range(resolved_k)]
        for ex in examples
    }

    manifest_data["status"] = "completed"
    manifest_data["completed_questions"] = len(examples)
    manifest_data["completed_completions"] = len(examples) * resolved_k
    atomic_write_jsonl(
        temp_dir / "raw_completions.jsonl",
        [rec for ex in examples for rec in records_by_ex[ex["example_id"]]],
        allow_nan=False,
    )
    atomic_write_json(out_dir / "run_manifest.json", manifest_data, allow_nan=False)
    atomic_write_json(summaries_dir / f"run_manifest_{stage}_{temp_tag}.json", manifest_data, allow_nan=False)

    report_bundle = None
    if write_full_report:
        report_started = perf_counter()
        report_bundle = generate_self_consistency_report(
            records_by_ex,
            examples,
            summaries_dir,
            stage=stage,
            temperature=resolved_temp,
            max_k=resolved_k,
            validation_selection=ctx.get("validation_selection"),
            gumbel_profile=gumbel_profile,
            e0_per_question_path=e0_per_question_path,
            e1_per_question_path=e1_per_question_path,
            oracle_per_question_path=oracle_per_question_path,
        )
        if profile_resources:
            elapsed_report = perf_counter() - report_started
            finish_reporting(
                out_dir,
                reporting_seconds=elapsed_report,
                offline_seconds=elapsed_report,
                total_seconds=elapsed_report,
            )

    return {
        "stage": stage,
        "temperature": resolved_temp,
        "temperature_tag": temp_tag,
        "temp_dir": temp_dir,
        "summaries_dir": summaries_dir,
        "records_by_ex": records_by_ex,
        "examples": examples,
        "gumbel_memory_profile": gumbel_profile,
        "report_bundle": report_bundle,
    }


def run_validation_sweep(
    wrapper,
    ctx: Dict[str, Any],
    output_dir: Path | str,
    *,
    temperatures: Sequence[float] = DEFAULT_VALIDATION_TEMPERATURES,
    num_completions: Optional[int] = None,
    batch_size: int = 4,
    resume: bool = True,
    compact_trace: bool = True,
    profile_resources: bool = False,
) -> Dict[str, Any]:
    """Evaluate candidate temperatures on the validation split and freeze T*.

    Selection metric: Voting@K accuracy (`k == num_completions`), breaking ties
    deterministically in favor of the lower temperature.
    """
    cand_temps = [float(t) for t in temperatures]
    if not cand_temps:
        raise ValueError("At least one candidate temperature must be provided.")
    for t in cand_temps:
        if math.isnan(t) or t < 0:
            raise ValueError(f"Invalid candidate temperature: {t!r}")

    out_dir = Path(output_dir)
    summaries_dir = out_dir / "summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    resolved_k = int(num_completions if num_completions is not None else ctx.get("num_completions", DEFAULT_NUM_COMPLETIONS))
    examples = ctx["examples"]
    n_val = len(examples)

    sweep_rows: List[Dict[str, Any]] = []
    runs_by_temp: Dict[float, Dict[str, Any]] = {}

    for temp in cand_temps:
        temp_ctx = {**ctx, "temperature": temp}
        t_summaries = summaries_dir / format_temperature_tag(temp)
        t_res = run_temperature_stage(
            wrapper,
            temp_ctx,
            out_dir,
            temperature=temp,
            num_completions=resolved_k,
            batch_size=batch_size,
            resume=resume,
            compact_trace=compact_trace,
            profile_resources=profile_resources,
            profile_gumbel_memory=len(runs_by_temp) == 0,
            write_full_report=False,
        )
        records_by_ex = t_res["records_by_ex"]
        per_q_rows, _ = evaluate_nested_prefixes(records_by_ex, examples, max_k=resolved_k)
        k_rows = [r for r in per_q_rows if int(r["k"]) == resolved_k]
        correct = sum(bool(r["voting_exact_match"]) for r in k_rows)
        oracle_ok = sum(bool(r["oracle_exact_match"]) for r in k_rows)
        parsed = sum(bool(r["voting_parse_success"]) for r in k_rows)

        c20_correct = None
        c20_acc = None
        if n_val >= STAGE_COUNTS["evaluation"]:
            c20_ids = {ex["example_id"] for ex in examples[: STAGE_COUNTS["evaluation"]]}
            c20_rows = [r for r in k_rows if r["example_id"] in c20_ids]
            c20_correct = sum(bool(r["voting_exact_match"]) for r in c20_rows)
            c20_acc = 100.0 * c20_correct / len(c20_rows)

        # Also compute Voting@1..K summary per candidate temperature for visibility.
        at_k_acc = {}
        for k_sub in range(1, resolved_k + 1):
            sub_rows = [r for r in per_q_rows if int(r["k"]) == k_sub]
            at_k_acc[f"voting_at_{k_sub}_accuracy_percent"] = 100.0 * sum(
                bool(r["voting_exact_match"]) for r in sub_rows
            ) / len(sub_rows)

        sweep_rows.append({
            "stage": ctx["stage"],
            "validation_split": ctx["validation_split"],
            "sample_count": n_val,
            "temperature": temp,
            "temperature_tag": format_temperature_tag(temp),
            "num_completions": resolved_k,
            "voting_at_k_correct": correct,
            "voting_at_k_accuracy_percent": 100.0 * correct / n_val,
            "oracle_at_k_accuracy_percent": 100.0 * oracle_ok / n_val,
            "voting_parse_rate_percent": 100.0 * parsed / n_val,
            "canonical_20_voting_at_k_correct": c20_correct,
            "canonical_20_voting_at_k_accuracy_percent": c20_acc,
            **at_k_acc,
            "t_dir": str(t_res["temp_dir"]),
        })
        runs_by_temp[temp] = t_res

    # Deterministic selection: highest Voting@K correct count, tie-broken by lowest T.
    winner_row = min(
        sweep_rows,
        key=lambda r: (-int(r["voting_at_k_correct"]), float(r["temperature"])),
    )
    winning_t = float(winner_row["temperature"])
    for row in sweep_rows:
        row["is_selected"] = bool(math.isclose(float(row["temperature"]), winning_t, rel_tol=0.0, abs_tol=1e-9))

    selection = {
        "status": "frozen",
        "protocol_version": PROTOCOL_VERSION,
        "stage": ctx["stage"],
        "validation_split": ctx["validation_split"],
        "sample_count": n_val,
        "num_completions": resolved_k,
        "selection_metric": f"voting_at_{resolved_k}_accuracy",
        "tie_break_rule": "lowest_temperature",
        "candidate_temperatures": cand_temps,
        "selected_temperature": winning_t,
        "selected_temperature_tag": format_temperature_tag(winning_t),
        "results_by_temperature": sweep_rows,
    }
    selection_path = out_dir / "validation_temperature_selection.json"
    atomic_write_json(selection_path, selection, allow_nan=False)
    atomic_write_json(summaries_dir / "validation_temperature_selection.json", selection, allow_nan=False)
    write_csv(summaries_dir / "sc_validation_temperature_summary.csv", sweep_rows)

    winner_run = runs_by_temp[winning_t]
    report_bundle = generate_self_consistency_report(
        winner_run["records_by_ex"],
        examples,
        summaries_dir,
        stage=ctx["stage"],
        temperature=winning_t,
        max_k=resolved_k,
        validation_selection=selection,
        gumbel_profile=winner_run["gumbel_memory_profile"],
    )

    print(
        f"\n✅ Frozen validation temperature T* = {winning_t:g} "
        f"(Voting@{resolved_k}: {winner_row['voting_at_k_correct']}/{n_val} = "
        f"{winner_row['voting_at_k_accuracy_percent']:.2f}%) -> {selection_path}",
        flush=True,
    )
    return {
        "selection": selection,
        "selection_path": selection_path,
        "results_by_temperature": sweep_rows,
        "winner_run": winner_run,
        "report_bundle": report_bundle,
    }


def run_report_only(
    output_dir: Path | str,
    *,
    stage: str = "test",
    temperature: Optional[float] = None,
    selection_file: Optional[Path | str] = None,
    validation_split: str = "combined_70",
    num_completions: int = DEFAULT_NUM_COMPLETIONS,
    num_samples: Optional[int] = None,
    sample_slice: Optional[Tuple[int, int]] = None,
    e0_per_question_path: Optional[Path | str] = None,
    e1_per_question_path: Optional[Path | str] = None,
    oracle_per_question_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Regenerate offline SC tables, statistical tests, plots, and report.md from disk."""
    out_dir = Path(output_dir)
    if selection_file is None and (out_dir / "validation_temperature_selection.json").is_file() and temperature is None:
        selection_file = out_dir / "validation_temperature_selection.json"

    ctx = context(
        stage=stage,
        validation_split=validation_split,
        temperature=temperature,
        selection_file=selection_file,
        num_completions=num_completions,
        num_samples=num_samples,
        sample_slice=sample_slice,
    )
    resolved_temp = float(ctx["temperature"])
    temp_tag = format_temperature_tag(resolved_temp)
    temp_dir = out_dir / stage / temp_tag
    if not temp_dir.is_dir():
        raise ValueError(f"Expected completion directory not found: {temp_dir}")

    records_by_ex = load_completion_ledger(
        temp_dir,
        ctx["examples"],
        num_completions=num_completions,
        expected_temperature=resolved_temp,
    )
    manifest_path = out_dir / "summaries" / f"run_manifest_{stage}_{temp_tag}.json"
    gumbel_profile = None
    if manifest_path.is_file():
        gumbel_profile = json.loads(manifest_path.read_text()).get("gumbel_memory_profile")

    return generate_self_consistency_report(
        records_by_ex,
        ctx["examples"],
        out_dir / "summaries",
        stage=stage,
        temperature=resolved_temp,
        max_k=num_completions,
        validation_selection=ctx.get("validation_selection"),
        gumbel_profile=gumbel_profile,
        e0_per_question_path=e0_per_question_path,
        e1_per_question_path=e1_per_question_path,
        oracle_per_question_path=oracle_per_question_path,
    )
