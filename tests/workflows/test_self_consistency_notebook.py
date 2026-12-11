"""Workflow tests for notebooks/gsm8k/E0_Stochastic_Self_Consistency_Colab.ipynb."""

import csv
import json
from pathlib import Path
import nbformat

from dlm_project.tasks.gsm8k import experiment_protocol as ep
from dlm_project.tasks.gsm8k import self_consistency as sc
from dlm_project.tasks.gsm8k import self_consistency_analysis as sca
from tests.tasks.test_self_consistency import _mock_wrapper


def _cell_by_id(nb, cell_id):
    return next(c for c in nb.cells if c.get("id") == cell_id)


def test_sc_notebook_schema_and_compilation():
    path = Path("notebooks/gsm8k/E0_Stochastic_Self_Consistency_Colab.ipynb")
    assert path.is_file()
    nb = nbformat.read(str(path), as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) == 12
    for cell in code_cells:
        assert cell.outputs == []
        assert cell.execution_count is None
        compile(cell.source, f"cell_{cell.id}", "exec")


def test_sc_notebook_end_to_end_execution_with_mocks(tmp_path, monkeypatch):
    nb = nbformat.read("notebooks/gsm8k/E0_Stochastic_Self_Consistency_Colab.ipynb", as_version=4)
    out_dir = tmp_path / "sc_nb_out"

    # Keep generation fast (gen_length=4) and test subset small (3 questions) for unit test speed
    orig_context = sc.context

    def fast_context(*args, **kwargs):
        if kwargs.get("stage") == "evaluation":
            kwargs["validation_split"] = "canonical_20"
            kwargs["num_samples"] = 2
        elif kwargs.get("stage") == "dev":
            kwargs["num_samples"] = 2
        elif kwargs.get("stage") == "test":
            kwargs["num_samples"] = 3
        ctx = orig_context(*args, **kwargs)
        ctx["common"]["generation"] = {"gen_length": 4, "steps": 4, "block_length": 4}
        return ctx

    monkeypatch.setattr(sc, "context", fast_context)

    # Create synthetic E0 CSV for the 3 test questions
    test_examples = ep.select_examples(ep.get_extended_manifest(), "test", expected_count=500)[:3]
    e0_csv = tmp_path / "e0_test_per_question.csv"
    with e0_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["example_id", "row_id", "question", "reference_answer", "method", "exact_match", "total_nfes"],
        )
        w.writeheader()
        for ex in test_examples:
            w.writerow({
                "example_id": ex["example_id"],
                "row_id": ex["row_id"],
                "question": ex["question"],
                "reference_answer": sca.extract_answer(ex["reference_solution"]),
                "method": "confidence",
                "exact_match": False,
                "total_nfes": 256,
            })

    displayed = []
    monkeypatch.setattr("IPython.display.display", lambda item: displayed.append(item))

    scope = {
        "IN_COLAB": False,
        "REPO_DIR": Path.cwd(),
        "DRIVE_ROOT": tmp_path,
        "OUTPUT_DIR": out_dir,
        "VALIDATION_SPLIT": "canonical_20",
        "VALIDATION_TEMPERATURES": (0.5, 0.7),
        "NUM_COMPLETIONS": 4,
        "BATCH_SIZE": 4,
        "COMPACT_TRACE": True,
        "RESUME": True,
        "TEST_SLICE": None,
        "E0_CSV": e0_csv,
        "E1_CSV": None,
        "ORACLE_CSV": None,
        "wrapper": _mock_wrapper(),
    }

    # Section 7 -> 8 -> 9 -> 10 -> 11
    exec(_cell_by_id(nb, "sec7_dev_code").source, scope)
    assert (out_dir / "dev/T0_7/raw_completions.jsonl").is_file()

    exec(_cell_by_id(nb, "sec8_val_code").source, scope)
    assert (out_dir / "validation_temperature_selection.json").is_file()
    assert scope["FROZEN_T"] in (0.5, 0.7)

    exec(_cell_by_id(nb, "sec9_test_code").source, scope)
    summaries_dir = out_dir / "summaries"
    assert (summaries_dir / "sc_test_summary.json").is_file()

    exec(_cell_by_id(nb, "sec10_stats_code").source, scope)
    assert scope["SUMMARY_BUNDLE"]["paired_tests"]

    exec(_cell_by_id(nb, "sec11_figs_code").source, scope)
    for stem in (
        "fig1_accuracy_vs_total_nfes",
        "fig2_oracle_vs_voting_accuracy",
        "fig3_correct_completions_distribution",
    ):
        assert (summaries_dir / "figures" / f"{stem}.png").is_file()
        assert (summaries_dir / "figures" / f"{stem}.pdf").is_file()
    assert (summaries_dir / "report.md").is_file()
