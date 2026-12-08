"""Exercise CARC Oracle@K against saved E1 trees without real model weights."""

import json

import pytest

from scripts import run_e1_oracle as cli
from dlm_project.tasks.gsm8k import experiment_1 as e1
from tests.tasks.test_oracle_analysis import _mock_wrapper, _write_saved_e1_checkpoint


METHODS = ("medal", "ab_medal")


def _read(path):
    return json.loads(path.read_text())


def _write(path, data):
    path.write_text(json.dumps(data))


def _snapshot(directory):
    return {str(p.relative_to(directory)): p.read_bytes()
            for p in directory.rglob("*") if p.is_file()}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    source = tmp_path / "saved E1 results"
    output = tmp_path / "oracle results"
    model_path = tmp_path / "prepared LLaDA"
    model_path.mkdir()
    (model_path / "config.json").write_text('{"model_type": "llada"}')
    wrapper = _mock_wrapper()
    real_context = e1.context

    def fixture_context(**kwargs):
        ctx = real_context(**kwargs)
        ctx["common"]["generation"] = {"gen_length": 5, "steps": 5, "block_length": 5}
        for example in ctx["examples"]:
            example["question"] = f"Mock question {example['example_id']}?"
            example["reference_solution"] = "#### 42"
            example["reference_answer"] = "42"
        return ctx

    monkeypatch.setattr(cli, "context", fixture_context)
    monkeypatch.setattr(cli, "load_model", lambda *args, **kwargs: wrapper)
    monkeypatch.setattr(cli.oracle.os, "sync", lambda: None, raising=False)

    def populate(count=2):
        ctx = fixture_context(stage="test", num_samples=count, methods=METHODS, budgets=(256,))
        wrapper.identity = {**ctx["common"]["model"], "mask_id": wrapper.mask_id}
        for example in ctx["examples"]:
            for method in METHODS:
                _write_saved_e1_checkpoint(
                    source / "test", method=method, example_id=example["example_id"],
                    row_id=example["row_id"], selected_correct=(method == "ab_medal"),
                )
        summaries = source / "summaries"
        summaries.mkdir(parents=True, exist_ok=True)
        manifest = {
            "protocol_version": e1.PROTOCOL_VERSION,
            "stage": "test", "status": "completed", "methods": list(METHODS),
            "budgets": [256, 512], "max_depth": 10, "num_candidates": 3,
            "batch_size": 8, "sample_count": count,
            "model": wrapper.identity,
            "examples": ctx["examples"],
            "resume_signature": {
                "settings": {
                    "protocol": e1.PROTOCOL_VERSION, "model": wrapper.identity,
                    "common": ctx["common"], "reward_mode": None,
                    "methods": list(METHODS), "budgets": [256, 512],
                    "max_depth": 10, "num_candidates": 3, "batch_size": 8,
                    "source_fingerprint": "historical-e1-source",
                },
                "examples": [{"example_id": ex["example_id"], "identity_hash": "fixture"}
                             for ex in ctx["examples"]],
            },
        }
        _write(summaries / "run_manifest_test.json", manifest)
        return ctx

    ctx = populate()
    args = ["--data-dir", str(source), "--output-dir", str(output),
            "--num-samples", "2", "--batch-size", "2",
            "--model-path", str(model_path), "--device", "cpu"]
    return {"source": source, "output": output, "model": model_path,
            "wrapper": wrapper, "ctx": ctx, "args": args, "populate": populate}


def _replace_arg(args, name, value):
    result = list(args)
    result[result.index(name) + 1] = str(value)
    return result


def test_cli_reuses_rank1_preserves_sources_and_resumes_without_forwards(prepared):
    before = _snapshot(prepared["source"])
    assert cli.main(prepared["args"]) == 0
    calls = len(prepared["wrapper"].model.calls)
    assert calls > 0
    summaries = prepared["output"] / "summaries"
    summary = _read(summaries / "oracle_summary.json")
    assert summary["matched_all_count"] == 2
    for row in summary["rank1_verification"]:
        assert row["exact_match_checked_count"] == row["exact_match_agreement_count"] == 2
        assert row["accuracy_diff_percent"] == 0
    assert summary["execution_stats"]["reused_rank1"] == 4
    assert summary["execution_stats"]["newly_completed_candidates"] > 0
    assert len(list((summaries / "figures").glob("*.png"))) == 4
    assert len(list((summaries / "figures").glob("*.pdf"))) == 4
    assert _read(prepared["output"] / "run_manifest.json")["status"] == "completed"
    assert _snapshot(prepared["source"]) == before

    assert cli.main(prepared["args"]) == 0
    assert len(prepared["wrapper"].model.calls) == calls
    assert _read(summaries / "oracle_summary.json")["execution_stats"]["resumed_questions"] == 4
    assert _snapshot(prepared["source"]) == before


def test_audit_only_checks_both_methods_without_loading_model(prepared, monkeypatch):
    monkeypatch.setattr(cli, "load_model", lambda *args, **kwargs: pytest.fail("Audit loaded weights"))
    before = _snapshot(prepared["source"])
    assert cli.main([*prepared["args"], "--audit-only"]) == 0
    assert not prepared["wrapper"].model.calls
    audit = _read(prepared["output"] / "preflight_audit.json")
    assert audit["matched_all_count"] == 2
    assert all(audit["by_method"][method]["question_count"] == 2 for method in METHODS)
    assert _snapshot(prepared["source"]) == before


@pytest.mark.parametrize("failure", ["missing-method", "missing-question", "wrong-reward", "wrong-reference", "rank1-score", "rank1-state"])
def test_invalid_saved_inputs_fail_before_loading_model(prepared, monkeypatch, failure):
    first, second = prepared["ctx"]["examples"]
    source = prepared["source"]
    checkpoint = source / "test" / "medal" / first["example_id"] / "checkpoints/256"
    if failure == "missing-method":
        (source / "test/ab_medal" / first["example_id"] / "checkpoints/256/tree.json").unlink()
    elif failure == "missing-question":
        for method in METHODS:
            (source / "test" / method / second["example_id"] / "checkpoints/256/tree.json").unlink()
    elif failure in {"wrong-reward", "wrong-reference", "rank1-score"}:
        metrics = _read(checkpoint / "metrics.json")
        if failure == "wrong-reward":
            metrics["reward_mode"] = "swd"
        elif failure == "wrong-reference":
            metrics["reference_solution"] = "#### 100"
        else:
            metrics["exact_match"] = not metrics["exact_match"]
        _write(checkpoint / "metrics.json", metrics)
    else:
        completion = _read(checkpoint / "completion.json")
        completion["token_ids"][0][3] = 1
        _write(checkpoint / "completion.json", completion)
    monkeypatch.setattr(cli, "load_model", lambda *args, **kwargs: pytest.fail("Invalid inputs loaded weights"))
    with pytest.raises((ValueError, FileNotFoundError, SystemExit)):
        cli.main(prepared["args"])


@pytest.mark.parametrize("relationship", ["same", "child", "parent", "symlink"])
def test_overlapping_output_is_rejected_without_source_writes(prepared, monkeypatch, relationship):
    source = prepared["source"]
    if relationship == "same":
        output = source
    elif relationship == "child":
        output = source / "new outputs"
    elif relationship == "parent":
        output = source.parent
    else:
        output = source.parent / "source alias"
        output.symlink_to(source, target_is_directory=True)
    before = _snapshot(source)
    monkeypatch.setattr(cli, "load_model", lambda *args, **kwargs: pytest.fail("Overlapping outputs loaded weights"))
    with pytest.raises((ValueError, SystemExit)):
        cli.main(_replace_arg(prepared["args"], "--output-dir", output))
    assert _snapshot(source) == before


@pytest.mark.parametrize("change", ["batch", "source"])
def test_resume_rejects_changed_batch_or_source(prepared, monkeypatch, change):
    monkeypatch.setattr(cli.oracle, "generate_oracle_figures", lambda *args, **kwargs: {})
    assert cli.main(prepared["args"]) == 0
    args = list(prepared["args"])
    if change == "batch":
        args = _replace_arg(args, "--batch-size", 4)
    else:
        first = prepared["ctx"]["examples"][0]
        path = prepared["source"] / "test/medal" / first["example_id"] / "checkpoints/256/tree.json"
        tree = _read(path)
        tree["nodes"][2]["immediate_reward"] += 0.01
        _write(path, tree)
    monkeypatch.setattr(cli, "load_model", lambda *args, **kwargs: pytest.fail("Incompatible resume loaded weights"))
    with pytest.raises((ValueError, SystemExit)):
        cli.main(args)


def test_audit_requires_500_canonical_questions_for_each_method(prepared, monkeypatch):
    ctx = prepared["populate"](500)
    args = _replace_arg(prepared["args"], "--num-samples", 500)
    monkeypatch.setattr(cli, "load_model", lambda *args, **kwargs: pytest.fail("Audit loaded weights"))
    assert cli.main([*args, "--audit-only"]) == 0
    audit = _read(prepared["output"] / "preflight_audit.json")
    assert audit["matched_all_count"] == 500
    assert audit["matched_all_ids"] == [ex["example_id"] for ex in ctx["examples"]]
    assert all(audit["by_method"][method]["question_count"] == 500 for method in METHODS)
    assert len(ctx["examples"]) == 500
    assert len({ex["example_id"] for ex in ctx["examples"]}) == 500

    missing = prepared["source"] / "test/ab_medal" / ctx["examples"][-1]["example_id"] / "checkpoints/256/tree.json"
    missing.unlink()
    with pytest.raises((ValueError, FileNotFoundError, SystemExit)):
        cli.main([*args, "--audit-only"])
