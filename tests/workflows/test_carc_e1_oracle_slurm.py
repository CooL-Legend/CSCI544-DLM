"""Exercise the Oracle@K launcher without a scheduler or model inference."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.workflows.test_carc_e2_swd_slurm import ROOT, invoke, job, value_after


SCRIPT = ROOT / "scripts/run_carc_e1_oracle_test.sbatch"


@pytest.fixture
def oracle_job(job):
    source = job["repo"] / "results/e1_test_500"
    source.mkdir(parents=True)
    (source / "source-marker.json").write_text('{"status":"completed"}')
    job["source"] = source
    return job


def test_oracle_defaults_dispatch_500_questions_offline_for_48_hours(oracle_job):
    assert subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True).returncode == 0
    directives = {line.removeprefix("#SBATCH ") for line in SCRIPT.read_text().splitlines()
                  if line.startswith("#SBATCH ")}
    assert {
        "--account=xiangren_1987", "--partition=gpu", "--gpus-per-task=a40:1",
        "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=64G", "--time=48:00:00",
        "--output=results/slurm/e1-oracle-%j.out", "--error=results/slurm/e1-oracle-%j.err",
    } <= directives
    for location in ("envs/dlm", "model-cache", "datasets"):
        assert f"/project2/xiangren_1987/group_37/{location}" in SCRIPT.read_text()

    result, record = invoke(oracle_job, script=SCRIPT)
    assert result.returncode == 0, result.stdout + result.stderr
    args, env = record["argv"], record["env"]
    assert args[:3] == [str(oracle_job["environment"] / "bin/python"), "-u",
                        str(oracle_job["repo"] / "scripts/run_e1_oracle.py")]
    expected = {
        "--num-samples": "500", "--batch-size": "8", "--device": "cuda",
        "--model-path": str(oracle_job["model"]),
        "--data-dir": str(oracle_job["source"]),
        "--output-dir": str(oracle_job["repo"] / "results/e1_oracle_test_500"),
    }
    for flag, value in expected.items():
        assert value_after(args, flag) == value
    assert "--no-resume" not in args
    assert all(env[k] == "1" for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"))
    assert env["TRANSFORMERS_CACHE"] == str(oracle_job["repo"] / ".cache/carc/huggingface/hub")
    assert env["HF_MODULES_CACHE"] == str(oracle_job["repo"] / ".cache/carc/huggingface/modules")
    assert env["HF_DATASETS_CACHE"] == oracle_job["env"]["HF_DATASETS_CACHE"]
    assert not Path(env["HF_DATASETS_CACHE"]).exists()
    assert sorted(p.name for p in oracle_job["model"].iterdir()) == ["config.json"]
    assert sorted(p.name for p in oracle_job["source"].iterdir()) == ["source-marker.json"]
    assert (oracle_job["source"] / "source-marker.json").read_text() == '{"status":"completed"}'
    # The launcher leaves output creation to the runner's read-only path guard.
    assert not (oracle_job["repo"] / "results/e1_oracle_test_500").exists()


def test_oracle_smoke_overrides_source_output_model_and_environment(oracle_job):
    snapshot = oracle_job["tmp"] / "explicit snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    source = oracle_job["tmp"] / "separate saved E1 results"
    source.mkdir()
    output = oracle_job["tmp"] / "oracle smoke results"
    result, record = invoke(oracle_job, ["2", "2"], script=SCRIPT, overrides={
        "E1_DATA_DIR": str(source), "ARTIFACT_ROOT": str(output), "MODEL_PATH": str(snapshot),
        "ENV_DIR": str(oracle_job["environment"]), "DLM_ENV": "/missing-env",
        "NUM_SAMPLES": "500", "BATCH_SIZE": "8", "RESULTS_DIR": "/unused-result-root",
    })
    assert result.returncode == 0, result.stdout + result.stderr
    args = record["argv"]
    assert value_after(args, "--num-samples") == "2"
    assert value_after(args, "--batch-size") == "2"
    assert value_after(args, "--data-dir") == str(source)
    assert value_after(args, "--output-dir") == str(output)
    assert value_after(args, "--model-path") == str(snapshot)


def test_oracle_environment_defaults_keep_source_separate_from_results_override(oracle_job):
    output_base = oracle_job["tmp"] / "new results"
    result, record = invoke(oracle_job, script=SCRIPT, overrides={
        "NUM_SAMPLES": "5", "BATCH_SIZE": "4", "RESULTS_DIR": str(output_base),
    })
    assert result.returncode == 0, result.stdout + result.stderr
    args = record["argv"]
    assert value_after(args, "--num-samples") == "5"
    assert value_after(args, "--batch-size") == "4"
    assert value_after(args, "--data-dir") == str(oracle_job["source"])
    assert value_after(args, "--output-dir") == str(output_base / "e1_oracle_test_500")


def test_oracle_spooled_script_finds_submission_checkout(oracle_job):
    spool_script = oracle_job["tmp"] / "slurm_script"
    shutil.copyfile(SCRIPT, spool_script)
    result, record = invoke(oracle_job, script=spool_script, remove=("REPO_DIR",),
                            overrides={"SLURM_SUBMIT_DIR": str(oracle_job["repo"])})
    assert result.returncode == 0, result.stdout + result.stderr
    assert record["cwd"] == str(oracle_job["repo"])
    assert value_after(record["argv"], "--data-dir") == str(oracle_job["source"])


@pytest.mark.parametrize("arguments", [["0"], ["501"], ["2", "0"], ["2", "eight"], ["2", "8", "extra"]])
def test_oracle_rejects_invalid_arguments_before_dispatch(oracle_job, arguments):
    result, record = invoke(oracle_job, arguments, script=SCRIPT)
    assert result.returncode == 2
    assert record is None


@pytest.mark.parametrize("remove,overrides", [
    (("SLURM_JOB_ID",), {}),
    ((), {"ENV_DIR": "/missing-prepared-environment"}),
    ((), {"MODEL_PATH": "/missing-local-snapshot"}),
    ((), {"E1_DATA_DIR": "/missing-saved-e1-results"}),
])
def test_oracle_requires_allocation_and_prepared_assets(oracle_job, remove, overrides):
    result, record = invoke(oracle_job, script=SCRIPT, remove=remove, overrides=overrides)
    assert result.returncode != 0
    assert record is None
