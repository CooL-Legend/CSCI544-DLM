"""Unit tests for Oracle@K (K<=5) candidate-selection evaluation and statistics."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dlm_project.tasks.gsm8k import oracle_analysis as oa
from dlm_project.tasks.gsm8k.e0_tokens import resolve_termination_tokens


class OracleMockTokenizer:
    eos_token_id = 4
    pad_token_id = 4

    def get_vocab(self):
        return {
            "[MASK]": 0,
            "\n####": 1,
            "42": 2,
            "99": 3,
            "<|endoftext|>": 4,
            "<|eot_id|>": 5,
            "7": 6,
            "step": 7,
        }

    def convert_ids_to_tokens(self, i):
        return next(k for k, v in self.get_vocab().items() if v == i)

    def decode(self, ids, skip_special_tokens=False):
        toks = []
        for i in ids:
            if skip_special_tokens and i in (0, 4, 5):
                continue
            toks.append(self.convert_ids_to_tokens(int(i)))
        return " ".join(toks)


class OracleMockModel:
    """Deterministic mock DLM: candidate token at output pos 0 selects final answer."""

    device = torch.device("cpu")
    config = SimpleNamespace(vocab_size=8, eos_token_id=4)

    def __init__(self, prompt_len=3, answer_by_first_token=None):
        self.prompt_len = prompt_len
        self.answer_by_first_token = answer_by_first_token or {6: 2, 7: 3}
        self.calls = []

    def __call__(self, ids, attention_mask=None):
        assert not torch.is_grad_enabled()
        self.calls.append((ids.clone(), None if attention_mask is None else attention_mask.clone()))
        bsz, seqlen = ids.shape
        logits = torch.full((bsz, seqlen, 8), -10.0)
        for row in range(bsz):
            first_out_tok = int(ids[row, self.prompt_len].item())
            ans_tok = self.answer_by_first_token.get(first_out_tok, 3)
            # Output pos 1 -> "####", pos 2 -> ans_tok, pos 3.. -> eos
            if seqlen > self.prompt_len + 1:
                logits[row, self.prompt_len + 1, 1] = 8.0
            if seqlen > self.prompt_len + 2:
                logits[row, self.prompt_len + 2, ans_tok] = 9.0
            for pos in range(self.prompt_len + 3, seqlen):
                logits[row, pos, 4] = 6.0
        return SimpleNamespace(logits=logits)


def _mock_wrapper(prompt_len=3, answer_by_first_token=None):
    tok = OracleMockTokenizer()
    model = OracleMockModel(prompt_len=prompt_len, answer_by_first_token=answer_by_first_token)
    return SimpleNamespace(
        model=model,
        tokenizer=tok,
        mask_id=0,
        identity={"family": "llada", "repo_id": "GSAI-ML/LLaDA-8B-Instruct", "revision": "test"},
    )


def _make_ctx(wrapper, gen_length=5):
    term = resolve_termination_tokens(wrapper.tokenizer, wrapper.model, wrapper.mask_id)
    return {
        "common": {"generation": {"gen_length": gen_length}},
        "termination": term,
        "pad_token_id": wrapper.tokenizer.pad_token_id,
        "model": wrapper.identity,
    }


def _write_saved_e1_checkpoint(
    root: Path,
    *,
    method: str,
    example_id: str,
    row_id: int,
    budget: int = 256,
    prompt_ids=(7, 7, 7),
    gen_length: int = 5,
    candidate_specs=None,
    selected_correct: bool = False,
    include_completion_json: bool = True,
    tamper_completion_prefix: bool = False,
):
    """Create a realistic read-only E1 saved checkpoint fixture on disk."""
    chk_dir = root / method / example_id / "checkpoints" / str(budget)
    q_dir = chk_dir.parent.parent
    chk_dir.mkdir(parents=True, exist_ok=True)

    # Default: 5 distinct candidates at depth d*=1 (varying token at output pos 0)
    if candidate_specs is None:
        candidate_specs = [
            (1, 0.90, 0.80, 7, 2),  # Rank 1: tok 7 -> mock produces 99 (incorrect)
            (2, 0.70, 0.60, 6, 3),  # Rank 2: tok 6 -> mock produces 42 (correct)
            (3, 0.50, 0.40, 2, 1),
            (4, 0.30, 0.20, 3, 1),
            (5, 0.10, 0.05, 1, 1),
        ]

    root_state = list(prompt_ids) + [0] * gen_length
    nodes = [
        {
            "node_id": 0,
            "parent_id": None,
            "depth": 0,
            "visits": len(candidate_specs),
            "reward_sum": sum(s[1] for s in candidate_specs),
            "mean_reward": 0.0,
            "immediate_reward": None,
            "candidate": False,
            "state_hash": oa.state_hash(root_state),
            "state": root_state,
            "action": None,
            "child_ids": [s[0] for s in candidate_specs],
            "evaluation_order": 0,
        }
    ]
    for order, (nid, mean_q, imm_r, tok, visits) in enumerate(candidate_specs, start=1):
        st = list(root_state)
        st[len(prompt_ids)] = tok
        nodes.append({
            "node_id": nid,
            "parent_id": 0,
            "depth": 1,
            "visits": visits,
            "reward_sum": mean_q * visits,
            "mean_reward": mean_q,
            "immediate_reward": imm_r,
            "candidate": True,
            "state_hash": oa.state_hash(st),
            "state": st,
            "action": {"output_position": 0, "token_id": tok, "confidence_score": 0.9},
            "child_ids": [],
            "evaluation_order": order,
        })

    # Add a shallower depth-0 duplicate / decoy or deeper insufficient-count node to verify strict d*
    sorted_ids = [s[0] for s in sorted(candidate_specs, key=lambda x: (-x[1], x[0]))]
    selected_id = sorted_ids[0]
    shortlist_ids = sorted_ids[:3]

    (chk_dir / "tree.json").write_text(json.dumps({
        "method": method,
        "budget": budget,
        "example_id": example_id,
        "seed": 1 + 5 * row_id,
        "nodes": nodes,
        "statistics": {},
    }))
    (chk_dir / "selection.json").write_text(json.dumps({
        "selected_node_id": selected_id,
        "selected_depth": 1,
        "candidate_ids": sorted_ids,
        "shortlist_ids": shortlist_ids,
    }))

    rank1_state = next(n["state"] for n in nodes if n["node_id"] == selected_id)
    ans_tok = 2 if selected_correct else 3
    ans_str = "42" if selected_correct else "99"
    comp_tokens = list(rank1_state)
    if tamper_completion_prefix:
        comp_tokens[len(prompt_ids)] = 1  # violates Rank-1 commitment
    comp_tokens[len(prompt_ids) + 1] = 1  # ####
    comp_tokens[len(prompt_ids) + 2] = ans_tok
    for pos in range(len(prompt_ids) + 3, len(comp_tokens)):
        comp_tokens[pos] = 4

    scoring_text = f"step\n#### {ans_str}"
    if include_completion_json:
        (chk_dir / "completion.json").write_text(json.dumps({
            "scoring_text": scoring_text,
            "raw_output": scoring_text,
            "token_ids": [comp_tokens],
            "completion_nfes": gen_length - 1,
            "completion_wall_seconds": 0.1,
            "score": {
                "predicted_answer": ans_str,
                "reference_answer": "42",
                "parse_success": True,
                "exact_match": selected_correct,
            },
        }))

    (chk_dir / "metrics.json").write_text(json.dumps({
        "method": method,
        "search_budget": budget,
        "example_id": example_id,
        "row_id": row_id,
        "question": f"Mock question {example_id}?",
        "reference_solution": "#### 42",
        "reference_answer": "42",
        "predicted_answer": ans_str,
        "exact_match": selected_correct,
        "parse_success": True,
        "search_nfes": budget,
        "completion_nfes": gen_length - 1,
        "total_nfes": budget + gen_length - 1,
        "selected_depth": 1,
        "selected_node_id": selected_id,
        "selected_q": nodes[1]["mean_reward"],
        "selected_state_hash": oa.state_hash(rank1_state),
        "reward_mode": "normalized_ig",
    }))
    (q_dir / "prompt.json").write_text(json.dumps({
        "prompt_ids": list(prompt_ids),
        "seed": 1 + 5 * row_id,
        "mask_id": 0,
        "gen_length": gen_length,
    }))
    return chk_dir


def test_discover_and_strict_dstar_pool_extraction(tmp_path):
    data_dir = tmp_path / "e1_eval"
    # Create split directories canonical_20 + extended_50
    _write_saved_e1_checkpoint(
        data_dir / "canonical_20/evaluation", method="medal", example_id="train:10", row_id=10,
        candidate_specs=[(1, 0.8, 0.5, 7, 2), (2, 0.6, 0.4, 6, 1), (3, 0.4, 0.3, 2, 1), (4, 0.2, 0.1, 3, 1), (5, 0.1, 0.0, 1, 1)],
    )
    # Underfilled strict d* pool (only 3 distinct candidates at d*)
    _write_saved_e1_checkpoint(
        data_dir / "extended_50/evaluation", method="ab_medal", example_id="train:20", row_id=20,
        candidate_specs=[(10, 0.9, 0.7, 6, 2), (11, 0.5, 0.4, 7, 1), (12, 0.2, 0.1, 2, 1)],
        selected_correct=True,
    )

    found = oa.discover_saved_e1_checkpoints(data_dir, stage="evaluation", budget=256)
    assert len(found) == 2

    audit = oa.audit_candidate_pools(found, max_k=5, min_c=3, gen_length=5, mask_id=0)
    assert audit["by_method"]["medal"]["coverage_5_pct"] == 100.0
    assert audit["by_method"]["ab_medal"]["coverage_3_pct"] == 100.0
    assert audit["by_method"]["ab_medal"]["coverage_5_pct"] == 0.0
    assert audit["by_method"]["ab_medal"]["rank1_reproduction_matched"] == 1

    # Verify Rank-1 mismatch raises explicitly
    bad_dir = _write_saved_e1_checkpoint(data_dir / "bad/evaluation", method="medal", example_id="train:99", row_id=99)
    sel = json.loads((bad_dir / "selection.json").read_text())
    sel["selected_node_id"] = 999
    (bad_dir / "selection.json").write_text(json.dumps(sel))
    with pytest.raises(ValueError, match="Rank-1 mismatch"):
        oa.extract_oracle_candidate_pool(bad_dir, max_k=5, min_c=3, gen_length=5, mask_id=0)


def test_rank1_reuse_validation_batch_parity_and_read_only(tmp_path):
    data_dir = tmp_path / "saved_trees"
    out_serial = tmp_path / "out_serial"
    out_batch = tmp_path / "out_batch"

    chk1 = _write_saved_e1_checkpoint(
        data_dir / "evaluation", method="medal", example_id="train:1", row_id=1, selected_correct=False,
    )
    # Tampered completion.json should be rejected so Rank-1 gets freshly completed
    _write_saved_e1_checkpoint(
        data_dir / "evaluation", method="ab_medal", example_id="train:1", row_id=1,
        selected_correct=False, tamper_completion_prefix=True,
    )
    before_bytes = (chk1 / "tree.json").read_bytes()

    w1 = _mock_wrapper()
    w4 = _mock_wrapper()
    ctx1 = _make_ctx(w1, gen_length=5)
    ctx4 = _make_ctx(w4, gen_length=5)

    recs = oa.discover_saved_e1_checkpoints(data_dir, stage="evaluation", budget=256)
    res_serial = oa.run_oracle_evaluation(w1, recs, ctx1, out_serial, batch_size=1, resume=True)
    res_batch = oa.run_oracle_evaluation(w4, recs, ctx4, out_batch, batch_size=4, resume=True)

    # Read-only check on saved trees
    assert (chk1 / "tree.json").read_bytes() == before_bytes
    assert not any((data_dir / "evaluation").rglob("oracle_candidates.json"))

    # Batch parity vs serial
    assert len(w4.model.calls) < len(w1.model.calls)
    for rs, rb in zip(res_serial["candidate_rows"], res_batch["candidate_rows"]):
        assert rs["predicted_answer"] == rb["predicted_answer"]
        assert rs["exact_match"] == rb["exact_match"]
        assert rs["reused_saved_completion"] == rb["reused_saved_completion"]

    # MEDAL reused saved Rank-1 (4 uncached), AB-MEDAL rejected tampered completion.json and hit cache for shared states
    m_row = next(r for r in res_batch["question_rows"] if r["method"] == "medal")
    ab_row = next(r for r in res_batch["question_rows"] if r["method"] == "ab_medal")
    assert m_row["rank1_reused_saved_completion"] is True
    assert ab_row["rank1_reused_saved_completion"] is False
    assert m_row["oracle_at_1"] is False
    assert m_row["oracle_at_3"] is True
    assert m_row["oracle_at_le5"] is True
    assert ab_row["oracle_at_1"] is False
    assert ab_row["oracle_at_le5"] is True

    # Verify resume=True does 0 additional GPU forwards
    calls_before = len(w4.model.calls)
    res_resumed = oa.run_oracle_evaluation(w4, recs, ctx4, out_batch, batch_size=4, resume=True)
    assert len(w4.model.calls) == calls_before
    assert res_resumed["summary"]["execution_stats"]["resumed_questions"] == 2


def test_strategies_pairwise_ranking_bootstrap_cis_and_figures(tmp_path):
    # Construct 3 questions per method (MEDAL and AB-MEDAL) directly via evaluate_question_oracle_strategies
    pool_info_base = {
        "row_id": 1,
        "seed": 6,
        "search_budget": 256,
        "reward_mode": "normalized_ig",
        "selected_depth": 10,
        "max_depth_reached": 10,
        "total_distinct_at_d_star": 5,
        "reference_solution": "#### 42",
        "reference_answer": "42",
        "recorded_e1_exact_match": False,
        "recorded_e1_predicted_answer": "99",
        "search_nfes": 256,
    }

    def make_cands(correct_flags, answers, q_vals, ig_vals=None):
        cands = []
        for idx, (ok, ans, qv) in enumerate(zip(correct_flags, answers, q_vals), start=1):
            cands.append({
                "reward_rank": idx,
                "node_id": idx,
                "depth": 10,
                "state_hash": f"h{idx}",
                "visits": 1,
                "mean_reward": qv,
                "immediate_reward": ig_vals[idx - 1] if ig_vals else qv,
                "evaluation_order": idx,
                "action": None,
                "is_selected": idx == 1,
                "is_shortlist": idx <= 3,
                "remaining_masks": 246,
                "completion_nfes": 246,
                "completion_wall_seconds": 0.1,
                "reused_saved_completion": idx == 1,
                "was_cached": False,
                "scoring_text": f"#### {ans}" if ans else "invalid",
                "raw_output": "",
                "predicted_answer": ans,
                "reference_answer": "42",
                "parse_success": ans is not None,
                "exact_match": ok,
            })
        return cands

    # Q1: Rank 1 wrong (99), Rank 2 & 3 correct (42) -> majority wins (42), recoverable_top3
    # Pairwise Q: 2 correct (0.7, 0.5) vs 3 wrong (0.9, 0.3, 0.1) -> 2/6 + 2/6 = 4/6 = 2/3
    q1_medal_c = make_cands([False, True, True, False, False], ["99", "42", "42", "11", "12"], [0.9, 0.7, 0.5, 0.3, 0.1])
    # Q2: Rank 1 wrong, Rank 4 correct -> recoverable_4_to_5, majority tie between 99 (rank1) and 42 (rank4) -> tie broken by rank1 (99)!
    q2_medal_c = make_cands([False, False, False, True, False], ["99", "10", "11", "42", "12"], [0.9, 0.8, 0.7, 0.6, 0.5])
    # Q3: Pool of size 2 (<3) for MEDAL only to test matched_ge3 exclusion!
    q3_medal_c = make_cands([True, False], ["42", "99"], [0.9, 0.4])

    q1_ab_c = make_cands([True, True, False, False, False], ["42", "42", "99", "11", "12"], [0.9, 0.7, 0.5, 0.3, 0.1])
    q2_ab_c = make_cands([False, True, False, False], ["99", "42", "42", "10"], [0.9, 0.7, 0.6, 0.1])
    q3_ab_c = make_cands([True, True, False], ["42", "42", "99"], [0.9, 0.8, 0.2])

    q_rows = []
    c_rows = []
    for method, pairs in (
        ("medal", [("q1", False, "99", q1_medal_c), ("q2", False, "99", q2_medal_c), ("q3", True, "42", q3_medal_c)]),
        ("ab_medal", [("q1", True, "42", q1_ab_c), ("q2", False, "99", q2_ab_c), ("q3", True, "42", q3_ab_c)]),
    ):
        for ex_id, rec_ok, rec_pred, cands in pairs:
            info = {
                **pool_info_base,
                "example_id": ex_id,
                "method": method,
                "total_distinct_at_d_star": len(cands),
                "recorded_e1_exact_match": rec_ok,
                "recorded_e1_predicted_answer": rec_pred,
            }
            q_row = oa.evaluate_question_oracle_strategies(info, cands, max_k=5)
            q_rows.append(q_row)
            for c in cands:
                c_rows.append({"example_id": ex_id, "row_id": 1, "method": method, "search_budget": 256, "selected_depth": 10, "pool_size": len(cands), **c})

    # Verify exact pairwise ranking on Q1 MEDAL: (0.7>0.3,0.1 -> 2), (0.5>0.3,0.1 -> 2) out of 2*3=6 -> 4/6
    assert q_rows[0]["within_question_pairwise_q_acc"] == pytest.approx(4.0 / 6.0)
    assert q_rows[0]["recoverability_bucket"] == "recoverable_top3"
    assert q_rows[0]["majority_at_le5_exact_match"] is True
    assert q_rows[1]["recoverability_bucket"] == "recoverable_4_to_5"
    assert q_rows[1]["majority_at_le5_tie_broken"] is True
    assert q_rows[1]["majority_at_le5_predicted_answer"] == "99"  # Rank 1 wins tie
    assert q_rows[1]["majority_at_le5_exact_match"] is False

    summary = oa.compute_oracle_summaries(q_rows, c_rows, n_boot=500, bootstrap_seed=7)
    # matched_ge3 excludes q3 because MEDAL pool_size=2 (<3)
    assert summary["matched_all_count"] == 3
    assert summary["matched_ge3_count"] == 2

    # Check expected random selection uses bootstrap_95 CI while binary uses wilson_95
    rand_entry = next(
        r for r in summary["method_comparison"]
        if r["method"] == "medal" and r["cohort"] == "all_evaluated" and r["strategy"] == "Random Selection (Expected)"
    )
    assert rand_entry["ci_method"] == "bootstrap_95"
    o3_entry = next(
        r for r in summary["method_comparison"]
        if r["method"] == "medal" and r["cohort"] == "matched_ge3" and r["strategy"] == "Oracle@3 (Primary Upper Bound)"
    )
    assert o3_entry["ci_method"] == "wilson_95"
    assert o3_entry["sample_count"] == 2

    # Verify tie handling in within-question pairwise ranking
    tie_cands = make_cands([True, False], ["42", "99"], [0.5, 0.5])
    assert oa._within_question_pairwise_acc(tie_cands, "mean_reward") == pytest.approx(0.5)

    # Verify 4 prioritized figures generate PNG and PDF files
    figs = oa.generate_oracle_figures(summary, tmp_path / "figs", budget=256, max_k=5)
    assert set(figs.keys()) == {
        "fig1_oracle_vs_reward_accuracy",
        "fig2_recoverability_breakdown",
        "fig3_reward_rank_vs_correctness",
        "fig4_accuracy_vs_nfes",
    }
    for paths in figs.values():
        assert paths["png"].is_file() and paths["png"].stat().st_size > 0
        assert paths["pdf"].is_file() and paths["pdf"].stat().st_size > 0
