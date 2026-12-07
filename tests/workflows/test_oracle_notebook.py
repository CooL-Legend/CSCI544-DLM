"""Workflow tests for notebooks/gsm8k/E1_Oracle_At_K_Colab.ipynb."""

import json
from pathlib import Path
import nbformat

from tests.tasks.test_oracle_analysis import (
    _make_ctx,
    _mock_wrapper,
    _write_saved_e1_checkpoint,
)


def _cell_by_id(nb, cell_id):
    return next(c for c in nb.cells if c.get("id") == cell_id)


def test_e1_oracle_notebook_schema_and_compilation():
    path = Path("notebooks/gsm8k/E1_Oracle_At_K_Colab.ipynb")
    assert path.is_file()
    nb = nbformat.read(str(path), as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) == 14
    for cell in code_cells:
        assert cell.outputs == []
        assert cell.execution_count is None
        compile(cell.source, f"cell_{cell.id}", "exec")


def test_e1_oracle_notebook_execution_flow(tmp_path, monkeypatch):
    nb = nbformat.read("notebooks/gsm8k/E1_Oracle_At_K_Colab.ipynb", as_version=4)
    data_dir = tmp_path / "saved_e1_eval"
    out_dir = tmp_path / "oracle_out"

    # Build 2 canonical + 1 extended synthetic questions for both MEDAL & AB-MEDAL
    for split, ex_id, row_id in (
        ("canonical_20", "train:10", 10),
        ("canonical_20", "train:11", 11),
        ("extended_50", "train:20", 20),
    ):
        for method in ("medal", "ab_medal"):
            _write_saved_e1_checkpoint(
                data_dir / split / "evaluation",
                method=method,
                example_id=ex_id,
                row_id=row_id,
                budget=256,
                gen_length=5,
                selected_correct=(method == "ab_medal" and row_id == 10),
            )

    wrapper = _mock_wrapper()
    base_ctx = _make_ctx(wrapper, gen_length=5)

    displayed = []
    monkeypatch.setattr("IPython.display.display", lambda item: displayed.append(item))

    scope = {
        "IN_COLAB": False,
        "REPO_DIR": Path.cwd(),
        "DRIVE_ROOT": tmp_path,
        "DATA_DIR": data_dir,
        "OUTPUT_DIR": out_dir,
        "STAGE": "evaluation",
        "BUDGET": 256,
        "METHODS": ("medal", "ab_medal"),
        "MAX_K": 5,
        "MIN_C": 3,
        "BATCH_SIZE": 2,
        "SMOKE_LIMIT": 2,
        "REUSE_SAVED_RANK1": True,
        "RESUME": True,
        "wrapper": wrapper,
        "base_ctx": base_ctx,
        "SHARED_COMPLETION_CACHE": {},
    }

    # Section 6: Zero-GPU Audit
    exec(_cell_by_id(nb, "sec6_audit_code").source, scope)
    assert len(scope["all_eval_records"]) == 6
    assert len(scope["smoke_records"]) == 4
    assert scope["audit"]["matched_ge3_count"] == 3

    # Section 8: Smoke run
    exec(_cell_by_id(nb, "sec8_smoke_code").source, scope)
    assert len(scope["smoke_out"]["question_rows"]) == 4

    # Section 9: Full eval run
    exec(_cell_by_id(nb, "sec9_eval70_code").source, scope)
    assert len(scope["eval_out"]["question_rows"]) == 6
    assert (out_dir / "eval_70/summaries/oracle_summary.json").is_file()
    for r1 in scope["eval_out"]["summary"]["rank1_verification"]:
        assert r1["exact_match_agreement_count"] == r1["exact_match_checked_count"] == 3
        assert r1["accuracy_diff_percent"] == 0.0
    assert all(r["oracle_at_3"] and r["oracle_at_le5"] for r in scope["eval_out"]["question_rows"])

    # Section 11: Statistical Tables
    exec(_cell_by_id(nb, "sec11_results_code").source, scope)
    assert "df_comp" in scope
    assert "df_r1" in scope

    # Section 12: Figures
    exec(_cell_by_id(nb, "sec12_figures_code").source, scope)
    fig_dir = out_dir / "eval_70/summaries/figures"
    for stem in (
        "fig1_oracle_vs_reward_accuracy",
        "fig2_recoverability_breakdown",
        "fig3_reward_rank_vs_correctness",
        "fig4_accuracy_vs_nfes",
    ):
        assert (fig_dir / f"{stem}.png").is_file()
        assert (fig_dir / f"{stem}.pdf").is_file()

    # Section 13: Single-question deep dive
    exec(_cell_by_id(nb, "sec13_inspect_code").source, scope)
    assert scope["target_ex_id"] in {"train:10", "train:11", "train:20"}

    # Standalone disk reload of Section 11 without ACTIVE_RUN_OUT
    scope.pop("ACTIVE_RUN_OUT")
    exec(_cell_by_id(nb, "sec11_results_code").source, scope)
    assert json.loads((out_dir / "eval_70/summaries/oracle_summary.json").read_text())["matched_ge3_count"] == 3
