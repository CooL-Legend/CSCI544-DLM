"""CLI runner for the Compute-Matched Non-Search Stochastic Self-Consistency Baseline.

Stages:
  1. `dev`: 5-question gate verifying stochastic decoding, seed isolation, atomic persistence,
     and float64 Gumbel memory profiling before validation/test execution.
  2. `validation` (or `evaluation`): evaluates T in {0.5, 0.7, 1.0} with K=4 completions on
     the 70-question validation cohort (`combined_70`, or `canonical_20` fallback), selects
     T* by Voting@4 (breaking ties toward lower T), and freezes `validation_temperature_selection.json`.
  3. `test`: generates K=4 completions across the 500 held-out GSM8K test questions at frozen T*,
     evaluates nested prefixes K in {1, 2, 3, 4}, joins/verifies E0/E1/Oracle baselines, runs paired
     exact McNemar + Bonferroni Clopper-Pearson + bootstrap tests, and exports plots and `report.md`.
"""

import argparse
import os
from pathlib import Path
from time import perf_counter
from typing import Optional

import torch

from dlm_project.tasks.gsm8k.self_consistency import (
    DEFAULT_NUM_COMPLETIONS,
    DEFAULT_VALIDATION_TEMPERATURES,
    context,
    load_model,
    run_report_only,
    run_temperature_stage,
    run_validation_sweep,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=("dev", "validation", "evaluation", "eval", "test"),
        default="dev",
        help="Evaluation stage (default: dev).",
    )
    parser.add_argument(
        "--val-split",
        choices=("combined_70", "canonical_20", "extended_50"),
        default="combined_70",
        help="Validation cohort to use when --stage validation/evaluation (default: combined_70).",
    )
    parser.add_argument(
        "--temperatures",
        nargs="+",
        type=float,
        default=list(DEFAULT_VALIDATION_TEMPERATURES),
        help="Candidate temperatures for validation sweep (default: 0.5 0.7 1.0).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Single decoding temperature (defaults to 0.7 in dev, or frozen selection in test).",
    )
    parser.add_argument(
        "--selection-file",
        type=Path,
        default=None,
        help="Path to frozen validation_temperature_selection.json (required or auto-detected for test).",
    )
    parser.add_argument(
        "--num-completions",
        type=int,
        default=DEFAULT_NUM_COMPLETIONS,
        help=f"Independent completions K per question (default: {DEFAULT_NUM_COMPLETIONS}).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Optional prefix question count within the stage.",
    )
    parser.add_argument(
        "--sample-slice",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        default=None,
        help="Optional 0-indexed half-open slice [START, END) of stage questions (e.g. 0 200 or 200 500).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Cooperative sequence batch size (default: 4).",
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("MODEL_PATH"),
        help="Local checkpoint directory or HuggingFace repo ID (defaults to MODEL_PATH or pinned Hub ID).",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Execution device (default: cuda).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        default=bool(os.environ.get("HF_HUB_OFFLINE", "") == "1"),
        help="Require all model/tokenizer files to be read strictly from local cache/path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("ARTIFACT_ROOT", "results/sc_baseline")),
        help="Root directory for saving self-consistency artifacts, CSVs, figures, and report.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        default=True,
        help="Disable per-completion checkpoint resumption.",
    )
    parser.add_argument(
        "--no-compact-trace",
        action="store_false",
        dest="compact_trace",
        default=True,
        help="Disable compact commit traces (not recommended for 2,000 completions).",
    )
    parser.add_argument(
        "--profile-resources",
        action="store_true",
        help="Record batch memory, forward calls, and elapsed time in resource sidecars.",
    )
    parser.add_argument(
        "--skip-gumbel-profile",
        action="store_true",
        help="Skip the pre-run float64 Gumbel sampling memory probe.",
    )
    parser.add_argument(
        "--e0-results",
        type=Path,
        default=None,
        help="Path to saved E0 per-question CSV (or directory containing it) for paired comparison.",
    )
    parser.add_argument(
        "--e1-results",
        type=Path,
        default=None,
        help="Path to saved E1 per-question CSV (or directory containing it) for paired comparison.",
    )
    parser.add_argument(
        "--oracle-results",
        type=Path,
        default=None,
        help="Path to saved Oracle per-question CSV (or directory containing it) for paired comparison.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Recompute CSVs, baseline joins, statistical tests, plots, and report.md from saved artifacts only.",
    )
    args = parser.parse_args(argv)

    norm_stage = "evaluation" if args.stage in ("validation", "evaluation", "eval") else args.stage
    selection_file: Optional[Path] = args.selection_file
    if selection_file is None and norm_stage == "test" and args.temperature is None:
        candidate = args.output_dir / "validation_temperature_selection.json"
        if candidate.is_file():
            selection_file = candidate

    temp_arg = args.temperature
    if norm_stage == "dev" and temp_arg is None and selection_file is None:
        temp_arg = 0.7

    sample_slice = tuple(args.sample_slice) if args.sample_slice is not None else None

    if args.report_only:
        bundle = run_report_only(
            args.output_dir,
            stage=norm_stage,
            temperature=temp_arg,
            selection_file=selection_file,
            validation_split=args.val_split,
            num_completions=args.num_completions,
            num_samples=args.num_samples,
            sample_slice=sample_slice,
            e0_per_question_path=args.e0_results,
            e1_per_question_path=args.e1_results,
            oracle_per_question_path=args.oracle_results,
        )
        print(f"Report regenerated at: {bundle['report_path']}")
        return 0

    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is requested but unavailable on this host.")

    ctx = context(
        stage=norm_stage,
        validation_split=args.val_split,
        temperature=temp_arg,
        selection_file=selection_file,
        num_completions=args.num_completions,
        num_samples=args.num_samples,
        sample_slice=sample_slice,
    )

    print("=" * 78)
    print("COMPUTE-MATCHED STOCHASTIC SELF-CONSISTENCY BASELINE (LLaDA-8B)")
    print(f"  Stage            : {norm_stage} ({ctx['validation_split']})")
    print(f"  Questions        : {len(ctx['examples'])} | K = {args.num_completions} | Total Completions = {len(ctx['examples']) * args.num_completions}")
    if norm_stage == "evaluation" and temp_arg is None:
        print(f"  Sweep Temps      : {args.temperatures} (freeze Voting@{args.num_completions}, lowest-T tie-break)")
    else:
        print(f"  Temperature      : {ctx['temperature']}")
    print(f"  Batch Size       : {args.batch_size} | Resume: {args.resume} | Compact Trace: {args.compact_trace}")
    print(f"  Output Dir       : {args.output_dir.resolve()}")
    print("=" * 78, flush=True)

    print(f"\nLoading pinned LLaDA model on {args.device} (local_files_only={args.local_files_only})...", flush=True)
    wrapper = load_model(
        ctx,
        model_path=args.model_path,
        device=args.device,
        local_files_only=args.local_files_only,
    )

    started = perf_counter()
    if norm_stage == "evaluation" and temp_arg is None:
        result = run_validation_sweep(
            wrapper,
            ctx,
            args.output_dir,
            temperatures=args.temperatures,
            num_completions=args.num_completions,
            batch_size=args.batch_size,
            resume=args.resume,
            compact_trace=args.compact_trace,
            profile_resources=args.profile_resources,
        )
        elapsed = perf_counter() - started
        sel = result["selection"]
        print(f"\nValidation Sweep Completed in {elapsed:.2f}s. Selected T* = {sel['selected_temperature']:g}")
        for row in result["results_by_temperature"]:
            mark = "*" if row["is_selected"] else " "
            print(
                f"  {mark} T={row['temperature']:g} | Voting@{args.num_completions}: "
                f"{row['voting_at_k_accuracy_percent']:.2f}% ({row['voting_at_k_correct']}/{row['sample_count']}) | "
                f"Oracle@{args.num_completions}: {row['oracle_at_k_accuracy_percent']:.2f}%"
            )
    else:
        result = run_temperature_stage(
            wrapper,
            ctx,
            args.output_dir,
            temperature=ctx["temperature"],
            num_completions=args.num_completions,
            batch_size=args.batch_size,
            resume=args.resume,
            compact_trace=args.compact_trace,
            profile_resources=args.profile_resources,
            profile_gumbel_memory=not args.skip_gumbel_profile,
            e0_per_question_path=args.e0_results,
            e1_per_question_path=args.e1_results,
            oracle_per_question_path=args.oracle_results,
        )
        elapsed = perf_counter() - started
        print(f"\nSelf-Consistency Stage Completed in {elapsed:.2f}s -> {result['summaries_dir']}")
        if result["report_bundle"]:
            for row in result["report_bundle"]["summary"]["aggregate"]:
                print(
                    f"  [{row['config_label']:22s}] Acc={row['accuracy_percent']:5.2f}% "
                    f"[{row['ci_95_low_percent']:5.1f}%, {row['ci_95_high_percent']:5.1f}%] | "
                    f"Oracle={row['oracle_accuracy_percent']:5.2f}% | "
                    f"Parse={row['voting_parse_rate_percent']:5.2f}% | "
                    f"Mean NFE={row['mean_total_nfes']:.1f}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
