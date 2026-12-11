"""Comprehensive unit tests for Stochastic Self-Consistency engine, persistence, stats & CLI."""

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dlm_project.experiments.manifests import digest
from dlm_project.tasks.gsm8k import experiment_protocol as ep
from dlm_project.tasks.gsm8k import self_consistency as sc
from dlm_project.tasks.gsm8k import self_consistency_analysis as sca
from scripts import run_self_consistency


class _RichAnswerModel:
    """Mock model whose logits allow valid `#### <num>` and occasional invalid outputs."""

    device = torch.device("cpu")
    config = SimpleNamespace(vocab_size=10, eos_token_id=8)

    def __init__(self, *, bias_by_row: dict[int, float] | None = None):
        self.calls = []
        self.bias_by_row = bias_by_row or {}

    def __call__(self, ids, attention_mask=None):
        self.calls.append((ids.clone(), None if attention_mask is None else attention_mask.clone()))
        bsz, seqlen = ids.shape
        # Token mapping:
        # 0=[MASK], 1=prompt, 2="Step", 3="####", 4=ref_num(or alt), 5="17", 6="99", 7="bad", 8=eos, 9=eot
        base = torch.tensor([-9.0, -4.0, 0.2, 2.2, 2.0, 1.95, 1.90, 0.5, -5.0, -6.0])
        logits = base.expand(bsz, seqlen, 10).clone()
        pos = torch.arange(seqlen, dtype=torch.float32)
        # Position preference: make "####" strongest near the end-2, numeric near end-1
        logits[:, :, 2] += torch.clamp(2.5 - pos * 0.4, min=-2.0)[None, :]
        logits[:, :, 3] += torch.where(pos >= max(0, seqlen - 3), 2.0, -0.5)[None, :]
        return SimpleNamespace(logits=logits)


class _RichTokenizer:
    eos_token_id = 8
    pad_token_id = 8
    vocab = {
        "[MASK]": 0,
        "Q": 1,
        "Step": 2,
        "####": 3,
        "10": 4,
        "17": 5,
        "99": 6,
        "bad": 7,
        "<|endoftext|>": 8,
        "<|eot_id|>": 9,
    }

    def get_vocab(self):
        return dict(self.vocab)

    def convert_ids_to_tokens(self, i):
        inv = {v: k for k, v in self.vocab.items()}
        return inv[int(i)]

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(
            inv[i] for i in ids if (not skip_special_tokens or i not in (0, 8, 9))
        )


def _mock_wrapper(model=None):
    ctx = ep.load_shared_protocol()
    return SimpleNamespace(
        model=model or _RichAnswerModel(),
        tokenizer=_RichTokenizer(),
        mask_id=0,
        device="cpu",
        identity={k: ctx["model"][k] for k in ("family", "repo_id", "revision")},
        encode_prompt=lambda text: torch.tensor([[1, 2]]),
    )


def _synthetic_records(examples, answers_by_idx, *, temperature=0.7, nfes=256):
    out = {}
    for ex_idx, ex in enumerate(examples):
        ex_id = ex["example_id"]
        ref_sol = ex["reference_solution"]
        ref_ans = sca.extract_answer(ref_sol)
        ans_list = answers_by_idx[ex_idx]
        recs = []
        for k, pred in enumerate(ans_list):
            parse_ok = pred is not None
            exact_ok = bool(parse_ok and pred == ref_ans)
            recs.append({
                "example_id": ex_id,
                "row_id": ex["row_id"],
                "completion_index": k,
                "completion_slot": k + 1,
                "seed": sc.completion_seed(ex["row_id"], k),
                "temperature": temperature,
                "predicted_answer": pred,
                "reference_answer": ref_ans,
                "parse_success": parse_ok,
                "exact_match": exact_ok,
                "completion_nfes": nfes,
                "completion_wall_seconds": 0.1,
                "first_terminator_position": None,
                "token_ids": [2, 3, 4],
                "score": {
                    "predicted_answer": pred,
                    "reference_answer": ref_ans,
                    "parse_success": parse_ok,
                    "exact_match": exact_ok,
                },
            })
        out[ex_id] = recs
    return out


def test_clopper_pearson_and_bonferroni_paired_ci_match_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")

    for k, n in ((0, 10), (10, 10), (3, 20), (15, 50), (0, 0)):
        lo, hi = sca.clopper_pearson_interval(k, n, alpha=0.025)
        if n == 0:
            assert (lo, hi) == (0.0, 1.0)
            continue
        exp_lo = 0.0 if k == 0 else float(scipy_stats.beta.ppf(0.0125, k, n - k + 1))
        exp_hi = 1.0 if k == n else float(scipy_stats.beta.ppf(1.0 - 0.0125, k + 1, n - k))
        assert abs(lo - exp_lo) < 1e-6
        assert abs(hi - exp_hi) < 1e-6

    # Check Bonferroni-combined exact Clopper-Pearson paired CI covers edge cases
    ci_zero = sca.bonferroni_clopper_pearson_paired_ci_95(20, 0, 0, 20)
    assert ci_zero[0] < 0.0 < ci_zero[1]
    assert -100.0 <= ci_zero[0] <= ci_zero[1] <= 100.0

    ci_mid = sca.bonferroni_clopper_pearson_paired_ci_95(200, 45, 20, 235)
    delta_prop = (45 - 20) / 500
    assert ci_mid[0] <= delta_prop <= ci_mid[1]
    assert -1.0 <= ci_mid[0] < ci_mid[1] <= 1.0


def test_completion_seed_collision_free_across_500_questions():
    ctx = sc.context(stage="test", temperature=0.7, num_samples=500)
    seeds = [
        sc.completion_seed(ex["row_id"], k)
        for ex in ctx["examples"]
        for k in range(4)
    ]
    assert len(seeds) == 2000
    assert len(set(seeds)) == 2000
    assert all(0 <= s < 2**63 for s in seeds)


def test_context_validation_cohorts_and_temperature_freeze(tmp_path):
    c70 = sc.context(stage="evaluation", validation_split="combined_70")
    c20 = sc.context(stage="evaluation", validation_split="canonical_20")
    c50 = sc.context(stage="evaluation", validation_split="extended_50")

    assert len(c70["examples"]) == 70
    assert len(c20["examples"]) == 20
    assert len(c50["examples"]) == 50
    assert c70["examples"][:20] == c20["examples"]
    assert c70["examples"][20:] == c50["examples"]

    t200 = sc.context(stage="test", temperature=0.7, sample_slice=(0, 200))
    t300 = sc.context(stage="test", temperature=0.7, sample_slice=(200, 500))
    t500 = sc.context(stage="test", temperature=0.7)
    assert len(t500["examples"]) == 500
    assert t200["examples"] + t300["examples"] == t500["examples"]
    # Prefix resumption maintains identical manifest_hash!
    assert t200["manifest_hash"] == t500["manifest_hash"]

    with pytest.raises(ValueError, match="requires a frozen temperature"):
        sc.context(stage="test")

    sel_file = tmp_path / "validation_temperature_selection.json"
    sel_file.write_text(json.dumps({
        "status": "frozen",
        "protocol_version": ep.PROTOCOL_VERSION,
        "selected_temperature": 0.7,
    }))
    loaded = sc.context(stage="test", selection_file=sel_file)
    assert loaded["temperature"] == 0.7

    with pytest.raises(ValueError, match="conflicts"):
        sc.context(stage="test", temperature=1.0, selection_file=sel_file)


def test_dev_gate_batch_parity_gumbel_profile_and_atomic_resumption(tmp_path):
    w_s = _mock_wrapper()
    w_b = _mock_wrapper()

    ctx_s = sc.context(stage="dev", temperature=0.7, num_samples=2)
    ctx_b = sc.context(stage="dev", temperature=0.7, num_samples=2)
    ctx_s["common"]["generation"] = {"gen_length": 6, "steps": 6, "block_length": 6}
    ctx_b["common"]["generation"] = {"gen_length": 6, "steps": 6, "block_length": 6}

    res_s = sc.run_temperature_stage(w_s, ctx_s, tmp_path / "serial", batch_size=1)
    res_b = sc.run_temperature_stage(w_b, ctx_b, tmp_path / "batch", batch_size=4)

    for ex in ctx_s["examples"]:
        ex_id = ex["example_id"]
        rs = res_s["records_by_ex"][ex_id]
        rb = res_b["records_by_ex"][ex_id]
        assert [r["token_ids"] for r in rs] == [r["token_ids"] for r in rb]
        assert [r["predicted_answer"] for r in rs] == [r["predicted_answer"] for r in rb]

    # Check Gumbel memory profile and artifacts
    gprof = res_b["gumbel_memory_profile"]
    assert gprof["commit_loop_granularity"] == "per_sequence_serial_within_batch"
    assert gprof["analytical_float64_gumbel_mib"] > gprof["analytical_float32_working_mib"]
    assert (tmp_path / "batch/dev/T0_7/raw_completions.jsonl").is_file()
    assert (tmp_path / "batch/summaries/report.md").is_file()

    # Simulate partial crash:
    # 1. Delete complete_c2.json on first question
    # 2. Corrupt completions/c3.json on second question
    # 3. Append duplicate + torn trailing JSON line to raw_completions.jsonl
    temp_dir = tmp_path / "batch/dev/T0_7"
    ex0 = ctx_b["examples"][0]["example_id"]
    ex1 = ctx_b["examples"][1]["example_id"]
    (temp_dir / "confidence" / ex0 / "complete_c2.json").unlink()
    (temp_dir / "confidence" / ex1 / "completions/c3.json").write_text("{corrupt")
    ledger = temp_dir / "raw_completions.jsonl"
    existing_lines = ledger.read_text().splitlines()
    ledger.write_text("\n".join([existing_lines[0], existing_lines[0], *existing_lines[1:], "{torn_line"]) + "\n")

    calls_before = len(w_b.model.calls)
    res_resumed = sc.run_temperature_stage(w_b, ctx_b, tmp_path / "batch", batch_size=4, resume=True)
    calls_after = len(w_b.model.calls)

    # Exactly 2 missing completions in one batch of gen_length=6 -> 6 forward calls!
    assert calls_after - calls_before == 6

    # Verify deduplicated raw_completions.jsonl has exactly N * K = 8 unique records
    clean_lines = ledger.read_text().splitlines()
    assert len(clean_lines) == 8
    keys = [(json.loads(line)["example_id"], json.loads(line)["completion_index"]) for line in clean_lines]
    assert len(set(keys)) == 8
    assert res_resumed["records_by_ex"][ex0][2]["token_ids"] == res_b["records_by_ex"][ex0][2]["token_ids"]


def test_validation_sweep_deterministic_lower_temp_tie_break(tmp_path):
    w = _mock_wrapper()
    ctx = sc.context(stage="evaluation", validation_split="canonical_20", num_samples=2)
    ctx["common"]["generation"] = {"gen_length": 4, "steps": 4, "block_length": 4}

    out = sc.run_validation_sweep(
        w, ctx, tmp_path / "val_run", temperatures=(0.5, 0.7, 1.0), batch_size=4
    )
    sel = out["selection"]
    assert sel["status"] == "frozen"
    assert sel["tie_break_rule"] == "lowest_temperature"
    assert (tmp_path / "val_run/validation_temperature_selection.json").is_file()
    assert (tmp_path / "val_run/summaries/sc_validation_temperature_summary.csv").is_file()
    # Deterministic lowest-T tie break on equal Voting@4
    best_acc = max(r["voting_at_k_correct"] for r in out["results_by_temperature"])
    tied_temps = [r["temperature"] for r in out["results_by_temperature"] if r["voting_at_k_correct"] == best_acc]
    assert sel["selected_temperature"] == min(tied_temps)


def test_nested_prefix_voting_disagreement_ties_and_expected_random():
    examples = sc.context(stage="dev", num_samples=4)["examples"]
    refs = [sca.extract_answer(ex["reference_solution"]) for ex in examples]
    # Design 4 questions testing every voting / disagreement / parse-fail rule:
    # Q0: [ref, "999", ref, "999"] -> K=1:ref(ok), K=2:disagree/tie broken to c0=ref(ok), K=3:ref(ok), K=4:tie(2v2) broken to ref(ok)
    # Q1: ["888", ref, ref, "888"] -> K=1:"888"(bad), K=2:tie broken to c0="888", K=3:ref(rescued! differs from c1!), K=4:tie broken to "888"
    # Q2: [None, None, ref, "777"] -> K=1:fail, K=2:both_fail -> incorrect, K=3:rescued to ref!, expected random@3 = 1/3 (parse fail = 0!)
    # Q3: [None, ref, ref, ref] -> K=1:fail, K=2:one_parse_fail, rescued to ref, K=4: 3/4 correct
    records = _synthetic_records(examples, [
        [refs[0], "999", refs[0], "999"],
        ["888", refs[1], refs[1], "888"],
        [None, None, refs[2], "777"],
        [None, refs[3], refs[3], refs[3]],
    ])

    pq, pc = sca.evaluate_nested_prefixes(records, examples, max_k=4)
    assert len(pq) == 16
    assert len(pc) == 16

    tables = sca.compute_aggregate_tables(pq, pc, stage="dev", max_k=4, n_boot=200)
    by_k = {r["k"]: r for r in tables["aggregate"]}

    # Check K=2 disagreement & tie diagnostics:
    # Q0: both parsed & different (disagree_both_parsed=True, tie=True)
    # Q1: both parsed & different (disagree_both_parsed=True, tie=True)
    # Q2: both parse fail (disagree_both_parsed=False, both_parse_fail=True, non_agree_any=True, tie=False)
    # Q3: one parse fail (disagree_both_parsed=False, one_parse_fail=True, non_agree_any=True, tie=False)
    assert by_k[2]["voting_at_2_disagreement_valid_rate_percent"] == pytest.approx(50.0)
    assert by_k[2]["voting_at_2_non_agreement_rate_percent"] == pytest.approx(100.0)
    assert by_k[2]["voting_at_2_one_parse_fail_rate_percent"] == pytest.approx(25.0)
    assert by_k[2]["voting_at_2_both_parse_fail_rate_percent"] == pytest.approx(25.0)
    assert by_k[2]["voting_tie_rate_percent"] == pytest.approx(50.0)
    # Q3 rescues C1 (None -> ref), so differs_from_c1 = 1/4 = 25%
    assert by_k[2]["differs_from_c1_rate_percent"] == pytest.approx(25.0)

    # Expected random at K=3 across ALL K completions (including parse failures as 0):
    # Q0: 2/3, Q1: 2/3, Q2: 1/3, Q3: 2/3 -> mean = 7/12 = 58.3333...%
    assert by_k[3]["random_expected_percent"] == pytest.approx(100.0 * 7.0 / 12.0)

    # K=4 accuracy: Q0(ref), Q1("888"), Q2(ref), Q3(ref) -> 3/4 = 75%
    assert by_k[4]["voting_accuracy_percent"] == pytest.approx(75.0)
    assert by_k[4]["oracle_accuracy_percent"] == pytest.approx(100.0)
    assert by_k[4]["oracle_voting_gap_percent"] == pytest.approx(25.0)


def test_verify_and_join_baselines_happy_and_tamper_rejection(tmp_path):
    examples = sc.context(stage="test", temperature=0.7, num_samples=4)["examples"]
    refs = [sca.extract_answer(ex["reference_solution"]) for ex in examples]
    records = _synthetic_records(examples, [
        [refs[0], refs[0], refs[0], refs[0]],
        [refs[1], "999", refs[1], "999"],
        ["888", "888", "888", "888"],
        [None, refs[3], refs[3], refs[3]],
    ])

    def _write_csv(path, fieldnames, rows):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    e0_csv = tmp_path / "e0_test_per_question.csv"
    _write_csv(
        e0_csv,
        ["example_id", "row_id", "question", "reference_answer", "method", "exact_match", "total_nfes"],
        [
            {
                "example_id": ex["example_id"],
                "row_id": ex["row_id"],
                "question": ex["question"],
                "reference_answer": sca.extract_answer(ex["reference_solution"]),
                "method": "confidence",
                "exact_match": i == 0,
                "total_nfes": 256,
            }
            for i, ex in enumerate(examples)
        ],
    )

    e1_csv = tmp_path / "e1_test_per_question.csv"
    e1_rows = []
    for method in ("medal", "ab_medal"):
        for budget in (256, 512):
            for i, ex in enumerate(examples):
                e1_rows.append({
                    "example_id": ex["example_id"],
                    "row_id": ex["row_id"],
                    "question": ex["question"],
                    "reference_answer": sca.extract_answer(ex["reference_solution"]),
                    "method": method,
                    "search_budget": budget,
                    "exact_match": (i % 2 == 0),
                    "total_nfes": budget + 250.5,
                })
    _write_csv(e1_csv, list(e1_rows[0].keys()), e1_rows)

    ora_csv = tmp_path / "oracle_per_question.csv"
    ora_rows = []
    for method in ("medal", "ab_medal"):
        for i, ex in enumerate(examples):
            ora_rows.append({
                "example_id": ex["example_id"],
                "row_id": ex["row_id"],
                "question": ex["question"],
                "reference_answer": sca.extract_answer(ex["reference_solution"]),
                "method": method,
                "search_budget": 256,
                "majority_at_3_exact_match": (i < 2),
                "total_nfes_at_3": 1007.0,
            })
    _write_csv(ora_csv, list(ora_rows[0].keys()), ora_rows)

    # Write matching companion run_manifest.json alongside CSVs
    (tmp_path / "run_manifest.json").write_text(json.dumps({
        "protocol_version": ep.PROTOCOL_VERSION,
        "model": ep.load_shared_protocol()["model"],
    }))

    # Happy path via generate_self_consistency_report
    out = sca.generate_self_consistency_report(
        records,
        examples,
        tmp_path / "summaries",
        stage="test",
        temperature=0.7,
        max_k=4,
        e0_per_question_path=e0_csv,
        e1_per_question_path=e1_csv,
        oracle_per_question_path=ora_csv,
        n_boot=200,
    )
    assert len(out["summary"]["paired_tests"]) == 7
    assert (tmp_path / "summaries/sc_test_paired_tests.csv").is_file()
    assert (tmp_path / "summaries/figures/fig1_accuracy_vs_total_nfes.png").is_file()
    assert (tmp_path / "summaries/figures/fig1_accuracy_vs_total_nfes.pdf").is_file()
    assert (tmp_path / "summaries/figures/fig2_oracle_vs_voting_accuracy.png").is_file()
    assert (tmp_path / "summaries/figures/fig3_correct_completions_distribution.png").is_file()
    assert (tmp_path / "summaries/report.md").is_file()

    # Tamper question text in E0 -> must raise!
    bad_e0 = tmp_path / "bad_e0.csv"
    _write_csv(
        bad_e0,
        ["example_id", "row_id", "question", "reference_answer", "method", "exact_match", "total_nfes"],
        [{
            "example_id": examples[0]["example_id"],
            "row_id": examples[0]["row_id"],
            "question": "Tampered question text",
            "reference_answer": refs[0],
            "method": "confidence",
            "exact_match": True,
            "total_nfes": 256,
        }],
    )
    with pytest.raises(ValueError, match="question text mismatch"):
        sca.verify_and_join_baseline_results(examples, e0_per_question_path=bad_e0)

    # Tamper protocol metadata in companion run_manifest.json -> must raise!
    bad_dir = tmp_path / "bad_meta"
    bad_dir.mkdir()
    (bad_dir / "run_manifest.json").write_text(json.dumps({"protocol_version": "wrong_v0"}))
    bad_meta_csv = bad_dir / "e0_test_per_question.csv"
    bad_meta_csv.write_text(e0_csv.read_text())
    with pytest.raises(ValueError, match="protocol_version"):
        sca.verify_and_join_baseline_results(examples, e0_per_question_path=bad_meta_csv)


def test_cli_report_only_regenerates_artifacts(tmp_path):
    w = _mock_wrapper()
    out_dir = tmp_path / "cli_run"
    ctx = sc.context(stage="dev", temperature=0.7, num_samples=2)
    ctx["common"]["generation"] = {"gen_length": 4, "steps": 4, "block_length": 4}
    sc.run_temperature_stage(w, ctx, out_dir, batch_size=4)

    (out_dir / "summaries/report.md").unlink()
    rc = run_self_consistency.main([
        "--stage", "dev",
        "--temperature", "0.7",
        "--num-samples", "2",
        "--output-dir", str(out_dir),
        "--report-only",
    ])
    assert rc == 0
    assert (out_dir / "summaries/report.md").is_file()
