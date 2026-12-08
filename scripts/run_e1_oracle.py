"""Oracle@K on the frozen E1 test results, with local model loading and safe resume.

Uses the analysis from E1_Oracle_At_K_Colab.ipynb (adi-e2, d8a2ef2).
No search, downloads, dependency installation or changes to saved E1 artifacts.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for entry in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import torch

from dlm_project.experiments.artifacts import save_json
from dlm_project.experiments.manifests import digest
from dlm_project.experiments.resources import source_fingerprint
from dlm_project.models.profiles import get_profile
from dlm_project.tasks.gsm8k.experiment_1 import PROTOCOL_VERSION, context, load_model
from dlm_project.tasks.gsm8k import oracle_analysis as oracle
from scripts.carc_paths import resolve_local_llada

METHODS = ("medal", "ab_medal")
BUDGET, MAX_K, MIN_C = 256, 5, 3
RUN_VERSION = "carc_e1_oracle_test_v1"


def _count(value):
    number = int(value)
    if not 1 <= number <= 500:
        raise argparse.ArgumentTypeError("must be an integer from 1 to 500")
    return number


def _hash_file(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _read_json(path):
    with path.open() as stream:
        return json.load(stream)


def _separate_paths(source, output):
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source E1 and Oracle output directories must be separate, not nested.")


def prepare_inputs(data_dir, ctx):
    """Require the requested canonical test prefix in both methods before loading a GPU."""
    manifest_path = data_dir / "summaries/run_manifest_test.json"
    manifest = _read_json(manifest_path)
    if manifest.get("stage") != "test" or manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Input must be an E1 test run (RIG), not E2/SWD/CMER results.")
    settings = manifest.get("resume_signature", {}).get("settings", {})
    for reward in (manifest.get("reward_mode"), settings.get("reward_mode")):
        # Historical E1 exports predate explicit reward_mode metadata.
        if reward not in (None, "normalized_ig"):
            raise ValueError("Saved E1 reward must be normalized_ig (RIG).")
    source_common = settings.get("common", manifest.get("common"))
    if source_common is not None and source_common != ctx["common"]:
        raise ValueError("Saved E1 protocol differs from the current prompt/generation/model configuration.")
    source_model = manifest.get("model") or settings.get("model", {})
    profile = get_profile("llada")
    for key, expected in (("family", "llada"), ("repo_id", profile["repo_id"]),
                          ("revision", profile["revision"])):
        if source_model.get(key) != expected:
            raise ValueError(f"Saved E1 model {key} does not match the pinned LLaDA model.")
    if type(source_model.get("mask_id")) is not int:
        raise ValueError("Saved E1 manifest must specify its model mask_id.")

    expected = {ex["example_id"]: ex for ex in ctx["examples"]}
    discovered = oracle.discover_saved_e1_checkpoints(
        data_dir, stage="test", budget=BUDGET, methods=METHODS,
        split_subdirs=("primary_200", "extended_300"),
    )
    by_key = {(r["example_id"], r["method"]): r for r in discovered}
    missing = [(ex_id, method) for ex_id in expected for method in METHODS
               if (ex_id, method) not in by_key]
    if missing:
        preview = ", ".join(f"{method}/{ex_id}" for ex_id, method in missing[:5])
        raise ValueError(f"Missing B=256 E1 checkpoints for {len(missing)} question/method pairs: {preview}")
    records = [by_key[(ex_id, method)] for ex_id in expected for method in METHODS]
    input_hashes = []
    for rec in records:
        checkpoint = rec["checkpoint_dir"]
        metrics = _read_json(checkpoint / "metrics.json")
        example = expected[rec["example_id"]]
        for key, value in (("method", rec["method"]), ("example_id", example["example_id"]),
                           ("row_id", example["row_id"]), ("search_budget", BUDGET),
                           ("question", example["question"]),
                           ("reference_solution", example["reference_solution"])):
            if metrics.get(key) != value:
                raise ValueError(f"Saved E1 {key} mismatch: {checkpoint}")
        if metrics.get("reward_mode") not in (None, "normalized_ig"):
            raise ValueError(f"Expected E1 normalized_ig reward: {checkpoint}")
        if type(metrics.get("exact_match")) is not bool or "predicted_answer" not in metrics:
            raise ValueError(f"Missing original E1 score: {checkpoint}")
        prompt = _read_json(rec["question_dir"] / "prompt.json")
        if (prompt.get("mask_id") != source_model["mask_id"]
                or prompt.get("gen_length") != ctx["common"]["generation"]["gen_length"]):
            raise ValueError(f"Saved E1 mask/generation mismatch: {checkpoint}")
        paths = [checkpoint / f"{name}.json" for name in ("tree", "selection", "completion", "metrics")]
        paths.append(rec["question_dir"] / "prompt.json")
        input_hashes.append({"method": rec["method"], "example_id": rec["example_id"],
                             "files": {p.name: _hash_file(p) for p in paths}})

    print(f"Auditing {len(expected)} questions x {len(METHODS)} methods at B={BUDGET}...", flush=True)
    audit = oracle.audit_candidate_pools(
        records, max_k=MAX_K, min_c=MIN_C,
        gen_length=ctx["common"]["generation"]["gen_length"], mask_id=source_model["mask_id"],
    )
    for pool in audit["records"]:
        if (pool["saved_rank1_completion"] is None
                or pool["rank1_matches_original_e1_exact_match"] is not True
                or pool["rank1_matches_original_e1_answer"] is not True):
            raise ValueError(f"Saved Rank-1 cannot reproduce E1: {pool['method']}/{pool['example_id']}")
    # Avoid duplicating token states in the small, human-readable audit report.
    audit_summary = {k: v for k, v in audit.items() if k != "records"}
    for method in METHODS:
        stats = audit_summary["by_method"][method]
        print(f"{method}: {stats['question_count']} questions | "
              f"Rank-1 reuse {stats['reusable_rank1_count']} | "
              f"mean pool {stats['mean_pool_size']:.2f} | "
              f"projected additional sequence NFEs {stats['projected_additional_nfes_at_le5']}", flush=True)
    return records, audit_summary, source_model, {
        "manifest_sha256": _hash_file(manifest_path), "checkpoints": input_hashes,
    }


def _validate_resume(output, identity):
    path = output / "run_manifest.json"
    if path.is_file():
        if _read_json(path).get("identity_hash") != digest(identity):
            raise ValueError("Oracle resume inputs or settings changed. Use a new output directory.")
    elif output.exists() and any(p.name != "preflight_audit.json" for p in output.iterdir()):
        raise ValueError("Existing Oracle output has no validated run manifest. Use a new output directory.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "results/e1_test_500")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/e1_oracle_test_500")
    parser.add_argument("--num-samples", type=_count, default=500)
    parser.add_argument("--batch-size", type=_count, default=8,
                        help="Candidate completion batch cap within one question/method (at most 4 new candidates).")
    parser.add_argument("--model-path", type=Path,
                        default=Path("/project2/xiangren_1987/group_37/model-cache"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--audit-only", action="store_true", help="Inspect saved trees without loading model weights.")
    args = parser.parse_args(argv)
    data_dir, output = args.data_dir.expanduser().resolve(), args.output_dir.expanduser().resolve()
    _separate_paths(data_dir, output)
    model_path = args.model_path.expanduser().resolve()
    # These also protect direct Python invocations outside the Slurm wrapper.
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    ctx = context(stage="test", num_samples=args.num_samples, methods=METHODS,
                  budgets=(BUDGET,), max_depth=10, num_candidates=MIN_C)
    started = perf_counter()
    records, audit, source_model, source_inputs = prepare_inputs(data_dir, ctx)
    for rec in records:
        _separate_paths(rec["checkpoint_dir"].resolve(), output)
        _separate_paths(data_dir, (output / rec["method"] / rec["example_id"]).resolve())
    identity = {
        "version": RUN_VERSION, "stage": "test", "data_dir": str(data_dir),
        "source_inputs": source_inputs, "source_fingerprint": source_fingerprint(),
        "common": ctx["common"], "model": source_model, "model_path": str(model_path),
        "device": args.device, "num_samples": args.num_samples, "batch_size": args.batch_size,
        "methods": list(METHODS), "budget": BUDGET, "max_k": MAX_K, "min_c": MIN_C,
        "reuse_saved_rank1": True, "bootstrap_samples": oracle.DEFAULT_BOOTSTRAP_SAMPLES,
        "bootstrap_seed": oracle.DEFAULT_BOOTSTRAP_SEED,
    }
    _validate_resume(output, identity)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "preflight_audit.json", audit)
    if args.audit_only:
        print(f"Audit passed. No model loaded. Report: {output / 'preflight_audit.json'}", flush=True)
        return 0

    manifest = {
        "status": "running", "stage": "test", "sample_count": args.num_samples,
        "question_method_count": len(records), "methods": list(METHODS),
        "search_budget": BUDGET, "max_k": MAX_K, "batch_size": args.batch_size,
        "source_dir": str(data_dir), "identity_hash": digest(identity), "identity": identity,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    save_json(output / "run_manifest.json", manifest)
    try:
        if args.device == "cuda":
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("This run requires a CUDA GPU supporting bfloat16.")
            torch.cuda.reset_peak_memory_stats()
        local_model = resolve_local_llada(model_path, model_path=model_path)
        wrapper = load_model(ctx, model_path=str(local_model), device=args.device, local_files_only=True)
        for key in ("family", "repo_id", "revision", "mask_id"):
            actual = wrapper.mask_id if key == "mask_id" else wrapper.identity.get(key)
            if actual != source_model.get(key):
                raise ValueError(f"Loaded model {key} differs from saved E1 artifacts.")
        ctx["model"] = wrapper.identity
        result = oracle.run_oracle_evaluation(
            wrapper, records, ctx, output, max_k=MAX_K, min_c=MIN_C,
            batch_size=args.batch_size, reuse_saved_rank1=True, resume=True,
        )
        summary = result["summary"]
        if len(result["question_rows"]) != len(records) or summary["matched_all_count"] != args.num_samples:
            raise RuntimeError("Oracle output did not cover every requested question/method pair.")
        for row in summary["rank1_verification"]:
            if (row["exact_match_checked_count"] != args.num_samples
                    or row["exact_match_agreement_count"] != args.num_samples
                    or abs(row["accuracy_diff_percent"]) > 1e-6):
                raise RuntimeError(f"Final Rank-1 E1 reproduction failed for {row['method']}.")
        manifest.update(status="completed", completed_question_methods=len(result["question_rows"]),
                        execution_stats=summary["execution_stats"], matched_ge3_count=summary["matched_ge3_count"])
        if args.device == "cuda":
            manifest["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated()
        print(f"Completed: {args.num_samples} questions, {len(records)} question/method outcomes.", flush=True)
        print(f"Results: {output / 'summaries/oracle_method_comparison.csv'}", flush=True)
    except BaseException as error:
        manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest.update(finished_at=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=perf_counter() - started)
        save_json(output / "run_manifest.json", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
