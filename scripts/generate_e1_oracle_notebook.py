"""Generator script to build notebooks/gsm8k/E1_Oracle_At_K_Colab.ipynb."""

from pathlib import Path
import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "notebooks/gsm8k/E1_Oracle_At_K_Colab.ipynb"


def _cell(cell_id: str, kind: str, source: str):
    if kind == "markdown":
        cell = nbf.v4.new_markdown_cell(source)
    elif kind == "code":
        cell = nbf.v4.new_code_cell(source)
    else:
        raise ValueError(f"Unknown cell kind: {kind}")
    cell["id"] = cell_id
    return cell


def build_oracle_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(_cell(
        "oracle_badge",
        "markdown",
        '<a href="https://colab.research.google.com/github/CooL-Legend/CSCI544-DLM/blob/adi-e2/notebooks/gsm8k/E1_Oracle_At_K_Colab.ipynb" target="_parent">'
        '<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a>',
    ))

    cells.append(_cell(
        "oracle_intro",
        "markdown",
        "# Experiment 1 Diagnostic: `oracle@K` ($K \\le 5$) Candidate Selection on Saved MEDAL & AB-MEDAL Trees ($B=256$, RIG)\n\n"
        "This notebook evaluates candidate-selection quality **without rerunning tree search** by reusing saved **Experiment 1 (RIG / `normalized_ig`)** search trees at budget $B = 256$ for both **MEDAL** and **AB-MEDAL**.\n\n"
        "### Strict Read-Only & Methodological Rules\n"
        "- **Read-Only Tree Reuse**: Saved E1 artifacts (`tree.json`, `selection.json`, `completion.json`, `metrics.json`) are read strictly read-only. All new candidate completions, tables, and figures are written to a separate `OUTPUT_DIR` (`results/e1_oracle_at_5`).\n"
        "- **Strict $d^*$ Candidate Pool ($K \\le 5$)**: Extracts up to $K=5$ distinct evaluated states at the original selection depth $d^*$ (ordered by backed-up mean reward $Q_R$ descending, `node_id` ascending), **always including the originally selected state at Rank 1** with **no cross-depth backfilling**.\n"
        "- **Completion & Rank-1 Verification**: Reuses valid saved Rank-1 completions from `completion.json` (and verifies Rank-1 accuracy reproduces the original E1 accuracy), while completing uncached candidates using deterministic LLaDA confidence decoding ($T=0$).\n\n"
        "### Evaluated Strategies & Metrics\n"
        "| Metric / Strategy | Role | Exact Definition & CI |\n"
        "|---|---|---|\n"
        "| **Oracle@1 (Reward-Selected)** | Deployable | Original Rank-1 reward-selected accuracy (Wilson 95% CI) |\n"
        "| **Random Selection** | Deployable | Question-level expected accuracy from uniform selection over evaluated pool (Bootstrap 95% CI) |\n"
        "| **Majority Voting** | Deployable | Most frequent valid extracted answer (`@3` and `@<=5`, ties broken by reward rank; Wilson 95% CI) |\n"
        "| **Oracle@3** | **Primary Diagnostic Upper Bound** | Best achievable accuracy among top 3 candidates; used for fair MEDAL vs. AB-MEDAL comparison on matched $\\ge 3$-candidate questions (Wilson 95% CI) |\n"
        "| **Oracle@≤5** | **Secondary Diagnostic Upper Bound** | Best achievable accuracy among up to 5 evaluated candidates — labeled `oracle@<=5`, not full best-in-tree accuracy (Wilson 95% CI) |\n"
        "| **Candidate Coverage** | Pool Diagnostic | % of questions with 3, 4, and 5 available distinct candidates at $d^*$ |\n"
        "| **Within-Question Pairwise Ranking** | Reward Calibration | $P(Q_R(s_{\\mathrm{correct}}) > Q_R(s_{\\mathrm{incorrect}}))$ on mixed questions (ties = 0.5, macro-averaged across eligible questions) |\n",
    ))

    # Section 1: GPU check
    cells.append(_cell(
        "sec1_gpu_md",
        "markdown",
        "## 1. Verify GPU Hardware\n"
        "Verify a CUDA GPU supporting `bfloat16` (recommended: L4 or A100 with $\\ge 22$ GiB VRAM).",
    ))
    cells.append(_cell(
        "sec1_gpu_code",
        "code",
        "import torch\n\n"
        "if not torch.cuda.is_available():\n"
        "    raise RuntimeError('CUDA GPU is required for candidate completion. Attach an L4 or A100 GPU runtime.')\n"
        "gpu = torch.cuda.get_device_properties(0)\n"
        "vram_gib = gpu.total_memory / (1024 ** 3)\n"
        "print(f'GPU: {gpu.name} | Total VRAM: {vram_gib:.2f} GiB')\n"
        "if vram_gib < 20.0:\n"
        "    raise RuntimeError('Unquantized BF16 LLaDA-8B requires >= 22 GiB VRAM (L4 or A100).')\n"
        "if not torch.cuda.is_bf16_supported():\n"
        "    raise RuntimeError('This GPU does not support bfloat16 inference.')\n"
        "print('✓ GPU hardware check passed.')\n",
    ))

    # Section 2: Repo setup
    cells.append(_cell(
        "sec2_repo_md",
        "markdown",
        "## 2. Repository Setup\n"
        "Clone or update `CooL-Legend/CSCI544-DLM` on branch `adi-e2` (or use local checkout outside Colab).",
    ))
    cells.append(_cell(
        "sec2_repo_code",
        "code",
        "from pathlib import Path\n"
        "import getpass\n"
        "import os\n"
        "import subprocess\n"
        "import sys\n"
        "import tempfile\n\n"
        "REPOSITORY = 'CooL-Legend/CSCI544-DLM'\n"
        "BRANCH = 'adi-e2'\n"
        "REPO_URL = f'https://github.com/{REPOSITORY}.git'\n"
        "IN_COLAB = 'google.colab' in sys.modules or Path('/content').is_dir()\n"
        "REPO_DIR = Path('/content/CSCI544-DLM') if IN_COLAB else next(\n"
        "    path for path in (Path.cwd(), *Path.cwd().parents)\n"
        "    if (path / 'src/dlm_project').is_dir()\n"
        ")\n\n"
        "def run_git(args, token=None):\n"
        "    env = {**os.environ, 'GIT_TERMINAL_PROMPT': '0'}\n"
        "    with tempfile.TemporaryDirectory() as tmp:\n"
        "        if token:\n"
        "            askpass = Path(tmp) / 'askpass.py'\n"
        "            askpass.write_text(\n"
        "                '#!/usr/bin/env python3\\nimport os, sys\\n'\n"
        "                \"print('x-access-token' if 'username' in sys.argv[1].lower() else os.environ['COLAB_GH_TOKEN'])\\n\"\n"
        "            )\n"
        "            askpass.chmod(0o700)\n"
        "            env.update(GIT_ASKPASS=str(askpass), COLAB_GH_TOKEN=token)\n"
        "        return subprocess.run(['git', '-c', 'credential.helper=', *args], env=env, capture_output=True, text=True)\n\n"
        "def remote_git(args):\n"
        "    result = run_git(args)\n"
        "    if result.returncode:\n"
        "        try:\n"
        "            from google.colab import userdata\n"
        "            token = userdata.get('GITHUB_TOKEN')\n"
        "        except Exception:\n"
        "            token = None\n"
        "        if not token:\n"
        "            token = getpass.getpass('GitHub token with read access to CooL-Legend/CSCI544-DLM: ')\n"
        "        try:\n"
        "            result = run_git(args, token)\n"
        "        finally:\n"
        "            del token\n"
        "    if result.returncode:\n"
        "        raise RuntimeError(result.stderr.strip() or 'GitHub clone/update failed.')\n\n"
        "def ensure_checkout():\n"
        "    def local_git(*args):\n"
        "        return subprocess.check_output(['git', '-C', str(REPO_DIR), *args], text=True).strip()\n"
        "    if REPO_DIR.exists():\n"
        "        if not (REPO_DIR / '.git').is_dir():\n"
        "            raise RuntimeError(f'{REPO_DIR} exists but is not a Git checkout.')\n"
        "        fetch_specs = local_git('config', '--get-all', 'remote.origin.fetch').splitlines()\n"
        "        branch_ref = f'refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}'\n"
        "        if not any(spec.lstrip('+') in (branch_ref, 'refs/heads/*:refs/remotes/origin/*') for spec in fetch_specs):\n"
        "            local_git('remote', 'set-branches', '--add', 'origin', BRANCH)\n"
        "        remote_git(['-C', str(REPO_DIR), 'fetch', 'origin', branch_ref])\n"
        "        exists = subprocess.run(['git', '-C', str(REPO_DIR), 'show-ref', '--verify', '--quiet', f'refs/heads/{BRANCH}']).returncode == 0\n"
        "        if exists:\n"
        "            local_git('switch', BRANCH)\n"
        "        else:\n"
        "            local_git('switch', '--create', BRANCH, '--track', f'origin/{BRANCH}')\n"
        "        local_git('merge', '--ff-only', f'origin/{BRANCH}')\n"
        "    else:\n"
        "        remote_git(['clone', '--branch', BRANCH, '--single-branch', REPO_URL, str(REPO_DIR)])\n"
        "    print(f\"Code ready: {REPO_DIR} | branch: {BRANCH} | commit: {local_git('rev-parse', '--short', 'HEAD')}\")\n\n"
        "if IN_COLAB:\n"
        "    ensure_checkout()\n"
        "else:\n"
        "    print(f'Using local repository checkout: {REPO_DIR}')\n\n"
        "os.chdir(REPO_DIR)\n"
        "for entry in (str(REPO_DIR), str(REPO_DIR / 'src')):\n"
        "    if entry not in sys.path:\n"
        "        sys.path.insert(0, entry)\n",
    ))

    # Section 3: Dependencies
    cells.append(_cell(
        "sec3_deps_md",
        "markdown",
        "## 3. Install Dependencies\n"
        "Install pinned LLaDA Colab dependencies and editable repository package.",
    ))
    cells.append(_cell(
        "sec3_deps_code",
        "code",
        "import site\n"
        "import subprocess\n"
        "import sys\n\n"
        "if IN_COLAB:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(REPO_DIR / 'requirements/llada-colab.txt')], check=True)\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '-e', str(REPO_DIR)], check=True)\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'matplotlib', 'pandas', 'seaborn'], check=True)\n"
        "    for pkg in [*site.getsitepackages(), site.getusersitepackages()]:\n"
        "        site.addsitedir(pkg)\n"
        "print('✓ Dependencies installed and package paths loaded.')\n",
    ))

    # Section 4: Pre-flight unit tests
    cells.append(_cell(
        "sec4_tests_md",
        "markdown",
        "## 4. Run Algorithmic Pre-Flight Unit Tests\n"
        "Verify candidate extraction, Rank-1 validation, majority-voting tie-breaking, within-question pairwise ranking, bootstrap CIs, and NFE accounting before loading model weights.",
    ))
    cells.append(_cell(
        "sec4_tests_code",
        "code",
        "import os\n"
        "import subprocess\n"
        "import sys\n\n"
        "env = {**os.environ, 'PYTHONPATH': f\"{REPO_DIR / 'src'}:{REPO_DIR}\"}\n"
        "res = subprocess.run(\n"
        "    [sys.executable, '-m', 'pytest', 'tests/tasks/test_oracle_analysis.py', 'tests/workflows/test_oracle_notebook.py', '-v'],\n"
        "    cwd=REPO_DIR, env=env, capture_output=True, text=True,\n"
        ")\n"
        "print(res.stdout)\n"
        "if res.returncode != 0:\n"
        "    print(res.stderr)\n"
        "    raise RuntimeError('Oracle pre-flight unit tests failed!')\n"
        "print('✓ All oracle@K algorithmic pre-flight unit tests passed.')\n",
    ))

    # Section 5: Mount Drive & Configure Read-Only Saved Trees + Output Path
    cells.append(_cell(
        "sec5_drive_md",
        "markdown",
        "## 5. Mount Google Drive & Locate Saved E1 (`B=256`, RIG) Trees\n"
        "Auto-detects your saved `results/e1_eval` trees (`canonical_20` + `extended_50`) on Drive and configures a separate `OUTPUT_DIR` so original E1 traces remain untouched.",
    ))
    cells.append(_cell(
        "sec5_drive_code",
        "code",
        "from pathlib import Path\n"
        "import os\n\n"
        "if IN_COLAB:\n"
        "    from google.colab import drive\n"
        "    drive.mount('/content/drive')\n"
        "    DRIVE_ROOT = Path('/content/drive/MyDrive/CSCI544-DLM')\n"
        "else:\n"
        "    DRIVE_ROOT = REPO_DIR / '.cache/e1_oracle_eval'\n\n"
        "DRIVE_ROOT.mkdir(parents=True, exist_ok=True)\n"
        "os.environ['HF_HUB_CACHE'] = str(DRIVE_ROOT / 'cache/hub')\n"
        "os.environ['HF_DATASETS_CACHE'] = str(DRIVE_ROOT / 'cache/datasets')\n\n"
        "# Configuration Controls\n"
        "STAGE = 'evaluation'\n"
        "BUDGET = 256\n"
        "METHODS = ('medal', 'ab_medal')\n"
        "MAX_K = 5\n"
        "MIN_C = 3\n"
        "BATCH_SIZE = 4           # 4 suited for L4/A100; lower to 2 if VRAM is tight\n"
        "SMOKE_LIMIT = 5          # First 5 canonical questions for smoke validation\n"
        "REUSE_SAVED_RANK1 = True\n"
        "RESUME = True\n\n"
        "# Optionally override DATA_DIR explicitly if your saved E1 trees live elsewhere:\n"
        "DATA_DIR_OVERRIDE = None\n"
        "search_candidates = [\n"
        "    Path(DATA_DIR_OVERRIDE) if DATA_DIR_OVERRIDE else None,\n"
        "    DRIVE_ROOT / 'results/e1_eval',\n"
        "    DRIVE_ROOT / 'LLaDA/GSM8K/experiment_1/results/e1_eval',\n"
        "    DRIVE_ROOT / 'results/e1_e3',\n"
        "    DRIVE_ROOT / 'LLaDA/GSM8K/experiment_1/results/e1_e3',\n"
        "    REPO_DIR / 'results/e1_eval',\n"
        "    REPO_DIR / 'results/e1_e3',\n"
        "]\n"
        "DATA_DIR = next(\n"
        "    (\n"
        "        p for p in search_candidates\n"
        "        if p is not None and p.is_dir() and any(\n"
        "            (p / sub).is_dir() for sub in ('canonical_20', 'extended_50', 'combined_70', STAGE, 'medal', 'ab_medal')\n"
        "        )\n"
        "    ),\n"
        "    search_candidates[1],\n"
        ")\n\n"
        "OUTPUT_DIR = DRIVE_ROOT / 'results/e1_oracle_at_5'\n"
        "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "print(f'Read-Only Saved Trees Dir : {DATA_DIR} (exists={DATA_DIR.is_dir()})')\n"
        "print(f'Oracle Output Directory   : {OUTPUT_DIR}')\n"
        "print(f'Config                    : stage={STAGE} | B={BUDGET} | K<={MAX_K} | methods={METHODS} | batch_size={BATCH_SIZE}')\n",
    ))

    # Section 6: Zero-GPU Pre-Flight Audit
    cells.append(_cell(
        "sec6_audit_md",
        "markdown",
        "## 6. Zero-GPU Pre-Flight Candidate Audit & Rank-1 Verification\n"
        "Scans the saved `B=256` trees without loading model weights to verify saved Rank-1 accuracy reproduction, report candidate coverage (`3 / 4 / 5`), and project additional completion NFEs.",
    ))
    cells.append(_cell(
        "sec6_audit_code",
        "code",
        "import pandas as pd\n"
        "from IPython.display import display\n"
        "from dlm_project.tasks.gsm8k.oracle_analysis import audit_candidate_pools, discover_saved_e1_checkpoints\n\n"
        "all_eval_records = discover_saved_e1_checkpoints(\n"
        "    DATA_DIR, stage=STAGE, budget=BUDGET, methods=METHODS,\n"
        "    split_subdirs=('canonical_20', 'extended_50'),\n"
        ")\n"
        "smoke_records = discover_saved_e1_checkpoints(\n"
        "    DATA_DIR, stage=STAGE, budget=BUDGET, methods=METHODS,\n"
        "    split_subdirs=('canonical_20', 'extended_50'), limit=SMOKE_LIMIT,\n"
        ")\n\n"
        "if not all_eval_records:\n"
        "    raise FileNotFoundError(\n"
        "        f'No saved E1 checkpoints at B={BUDGET} found under {DATA_DIR}. '\n"
        "        'Set DATA_DIR_OVERRIDE in Section 5 to your saved E1 output folder.'\n"
        "    )\n\n"
        "audit = audit_candidate_pools(all_eval_records, max_k=MAX_K, min_c=MIN_C)\n"
        "print(f'Discovered checkpoint records : {len(all_eval_records)} (smoke subset: {len(smoke_records)})')\n"
        "print(f'Matched questions (all)       : {audit[\"matched_all_count\"]}')\n"
        "print(f'Matched >=3 cands (primary)   : {audit[\"matched_ge3_count\"]}')\n\n"
        "audit_rows = []\n"
        "for m, s in audit['by_method'].items():\n"
        "    audit_rows.append({\n"
        "        'Method': m.upper(),\n"
        "        'Questions': s['question_count'],\n"
        "        'Cands=3 (%)': f\"{s['coverage_3_pct']:.1f}% ({s['coverage_counts'].get('3', 0)})\",\n"
        "        'Cands=4 (%)': f\"{s['coverage_4_pct']:.1f}% ({s['coverage_counts'].get('4', 0)})\",\n"
        "        'Cands=5 (%)': f\"{s['coverage_5_pct']:.1f}% ({s['coverage_counts'].get('5', 0)})\",\n"
        "        'Mean Pool Size': f\"{s['mean_pool_size']:.2f}\",\n"
        "        'Recorded E1 Acc': f\"{s['recorded_e1_accuracy_percent']:.2f}%\",\n"
        "        'Reusable Rank-1': f\"{s['reusable_rank1_count']}/{s['question_count']}\",\n"
        "        'Rank-1 E1 Match': f\"{s['rank1_reproduction_matched']}/{s['rank1_reproduction_checked']}\",\n"
        "        'Proj Add NFEs (@3)': s['projected_additional_nfes_at_3'],\n"
        "        'Proj Add NFEs (@<=5)': s['projected_additional_nfes_at_le5'],\n"
        "    })\n"
        "display(pd.DataFrame(audit_rows))\n",
    ))

    # Section 7: Load Model
    cells.append(_cell(
        "sec7_model_md",
        "markdown",
        "## 7. Cache & Load `LLaDA-8B-Instruct`\n"
        "Stages model from Drive to local NVMe if available and loads `LLaDA-8B-Instruct` (`bfloat16`) with varlen FlashAttention-2 batching.",
    ))
    cells.append(_cell(
        "sec7_model_code",
        "code",
        "import shutil\n"
        "from pathlib import Path\n"
        "from dlm_project.models.profiles import get_profile\n"
        "from dlm_project.tasks.gsm8k.e0_tokens import resolve_termination_tokens\n"
        "from dlm_project.tasks.gsm8k.experiment_1 import context, load_model\n\n"
        "base_ctx = context(stage=STAGE, methods=METHODS, budgets=(BUDGET,), max_depth=10, num_candidates=MIN_C, sample_slice=(0, 1))\n"
        "profile = get_profile('llada')\n"
        "model_name = profile['repo_id'].split('/')[-1]\n"
        "drive_model_dir = DRIVE_ROOT / 'models' / model_name\n"
        "runtime_model_dir = Path('/content/models') / model_name\n\n"
        "if IN_COLAB and drive_model_dir.is_dir() and not (runtime_model_dir / 'config.json').is_file():\n"
        "    print(f'Copying model from Google Drive to fast local NVMe: {runtime_model_dir}...')\n"
        "    shutil.copytree(drive_model_dir, runtime_model_dir)\n\n"
        "MODEL_PATH = str(runtime_model_dir if runtime_model_dir.is_dir() else (drive_model_dir if drive_model_dir.is_dir() else profile['repo_id']))\n"
        "print('Using model location:', MODEL_PATH)\n"
        "wrapper = load_model(base_ctx, model_path=MODEL_PATH, device='cuda', local_files_only=Path(MODEL_PATH).is_dir())\n"
        "termination = resolve_termination_tokens(wrapper.tokenizer, wrapper.model, wrapper.mask_id)\n"
        "pad_id = getattr(wrapper.tokenizer, 'pad_token_id', None) or termination['eos_token_id']\n"
        "base_ctx.update(termination=termination, pad_token_id=pad_id, model=wrapper.identity)\n"
        "SHARED_COMPLETION_CACHE = {}\n"
        "print(f\"✓ Model loaded: {wrapper.identity['family']} ({wrapper.identity['repo_id']} @ {wrapper.identity['revision']})\")\n",
    ))

    # Section 8: 5-Question Smoke Test
    cells.append(_cell(
        "sec8_smoke_md",
        "markdown",
        "## 8. Five-Question Smoke Test (MEDAL & AB-MEDAL, $K \\le 5$)\n"
        "Validates candidate extraction, Rank-1 reuse & E1 accuracy reproduction, batched completion, NFE accounting, and summary invariants on the first 5 questions before running all 70.",
    ))
    cells.append(_cell(
        "sec8_smoke_code",
        "code",
        "from time import perf_counter\n"
        "import pandas as pd\n"
        "from IPython.display import display\n"
        "from dlm_project.tasks.gsm8k.oracle_analysis import run_oracle_evaluation\n\n"
        "t0 = perf_counter()\n"
        "smoke_out = run_oracle_evaluation(\n"
        "    wrapper,\n"
        "    smoke_records,\n"
        "    base_ctx,\n"
        "    OUTPUT_DIR / 'smoke_5',\n"
        "    max_k=MAX_K,\n"
        "    min_c=MIN_C,\n"
        "    batch_size=BATCH_SIZE,\n"
        "    reuse_saved_rank1=REUSE_SAVED_RANK1,\n"
        "    resume=RESUME,\n"
        "    completion_cache=SHARED_COMPLETION_CACHE,\n"
        ")\n"
        "print(f'\\n✓ 5-question smoke test finished in {(perf_counter() - t0) / 60:.2f} minutes.')\n"
        "for r in smoke_out['question_rows']:\n"
        "    assert r['oracle_at_1'] <= r['oracle_at_3'] <= r['oracle_at_le5'], f'Monotonicity failed on {r[\"example_id\"]}'\n"
        "display(pd.DataFrame(smoke_out['summary']['rank1_verification']))\n"
        "display(pd.DataFrame(smoke_out['summary']['method_comparison'])[\n"
        "    ['method', 'cohort', 'strategy', 'strategy_type', 'ci_method', 'sample_count', 'accuracy_percent', 'ci_95_low_percent', 'ci_95_high_percent']\n"
        "])\n",
    ))

    # Section 9: 70-Question Evaluation
    cells.append(_cell(
        "sec9_eval70_md",
        "markdown",
        "## 9. Full 70-Question Evaluation (`canonical_20` + `extended_50`, $K \\le 5$)\n"
        "Runs resumable evaluation across all discovered validation questions for both MEDAL and AB-MEDAL, reusing Rank-1 completions and any completions already cached in `SHARED_COMPLETION_CACHE`.",
    ))
    cells.append(_cell(
        "sec9_eval70_code",
        "code",
        "from time import perf_counter\n"
        "from dlm_project.tasks.gsm8k.oracle_analysis import run_oracle_evaluation\n\n"
        "t0 = perf_counter()\n"
        "eval_out = run_oracle_evaluation(\n"
        "    wrapper,\n"
        "    all_eval_records,\n"
        "    base_ctx,\n"
        "    OUTPUT_DIR / 'eval_70',\n"
        "    max_k=MAX_K,\n"
        "    min_c=MIN_C,\n"
        "    batch_size=BATCH_SIZE,\n"
        "    reuse_saved_rank1=REUSE_SAVED_RANK1,\n"
        "    resume=RESUME,\n"
        "    completion_cache=SHARED_COMPLETION_CACHE,\n"
        ")\n"
        "ACTIVE_RUN_OUT = eval_out\n"
        "print(f'\\n✓ Full evaluation finished in {(perf_counter() - t0) / 60:.2f} minutes ({len(eval_out[\"question_rows\"])} question-method records).')\n"
        "print('Execution stats:', eval_out['summary']['execution_stats'])\n",
    ))

    # Section 10: Optional Held-Out Test Split (up to 500)
    cells.append(_cell(
        "sec10_test_md",
        "markdown",
        "## 10. (Optional) Held-Out Test Split Extension (`test`, 200 or 500 Questions)\n"
        "Set `RUN_TEST_SPLIT = True` if compute permits and you have saved `B=256` RIG trees for the held-out `test` split.",
    ))
    cells.append(_cell(
        "sec10_test_code",
        "code",
        "from dlm_project.tasks.gsm8k.oracle_analysis import discover_saved_e1_checkpoints, run_oracle_evaluation\n\n"
        "RUN_TEST_SPLIT = False\n"
        "TEST_DATA_DIR_OVERRIDE = None  # e.g. DRIVE_ROOT / 'results/e1_e3_test'\n"
        "TEST_LIMIT = 500\n\n"
        "if RUN_TEST_SPLIT:\n"
        "    test_data_dir = Path(TEST_DATA_DIR_OVERRIDE) if TEST_DATA_DIR_OVERRIDE else (DRIVE_ROOT / 'results/e1_e3_test')\n"
        "    test_records = discover_saved_e1_checkpoints(\n"
        "        test_data_dir, stage='test', budget=BUDGET, methods=METHODS,\n"
        "        split_subdirs=('primary_200', 'extended_300'), limit=TEST_LIMIT,\n"
        "    )\n"
        "    test_out = run_oracle_evaluation(\n"
        "        wrapper, test_records, base_ctx, OUTPUT_DIR / f'test_{TEST_LIMIT}',\n"
        "        max_k=MAX_K, min_c=MIN_C, batch_size=BATCH_SIZE,\n"
        "        reuse_saved_rank1=REUSE_SAVED_RANK1, resume=RESUME,\n"
        "        completion_cache=SHARED_COMPLETION_CACHE,\n"
        "    )\n"
        "    ACTIVE_RUN_OUT = test_out\n"
        "    print(f'✓ Test split evaluation finished ({len(test_out[\"question_rows\"])} records).')\n"
        "else:\n"
        "    print('Held-out test extension skipped (RUN_TEST_SPLIT = False).')\n",
    ))

    # Section 11: Statistical Tables & Diagnostics
    cells.append(_cell(
        "sec11_results_md",
        "markdown",
        "## 11. Statistical Comparisons, Reward-Ranking Diagnostics & NFE Accounting\n"
        "Reports:\n"
        "1. **Rank-1 E1 Reproduction Check** (verifying saved completions reproduce original E1 accuracy)\n"
        "2. **Candidate Coverage** (`3 / 4 / 5` candidates at $d^*$)\n"
        "3. **Deployable Strategies vs. Diagnostic Oracle Upper Bounds** (`matched_ge3` primary cohort & `all_evaluated`)\n"
        "4. **Between-Method Paired Comparisons** (AB-MEDAL vs. MEDAL on `matched_ge3` using **Oracle@3** as primary and **Oracle@≤5** as secondary)\n"
        "5. **Within-Method Comparisons** (`Reward-selected` vs. `Majority Voting`, `Random`, `Oracle@3`, and `Oracle@≤5` with paired bootstrap 95% CIs & McNemar p-values)\n"
        "6. **Recoverability Breakdown, Reward Rank vs. Correctness, and Within-Question Pairwise Ranking Accuracy** $P(Q_R(s_{\\mathrm{correct}}) > Q_R(s_{\\mathrm{incorrect}}))$\n"
        "7. **Additional Completion NFE Accounting**",
    ))
    cells.append(_cell(
        "sec11_results_code",
        "code",
        "import json\n"
        "import pandas as pd\n"
        "from IPython.display import Markdown, display\n\n"
        "# Allow standalone post-run inspection from disk if ACTIVE_RUN_OUT is not in memory\n"
        "RESULTS_SUMMARY_OVERRIDE = None\n"
        "if RESULTS_SUMMARY_OVERRIDE:\n"
        "    active_summaries_dir = Path(RESULTS_SUMMARY_OVERRIDE)\n"
        "    summary_bundle = json.loads((active_summaries_dir / 'oracle_summary.json').read_text())\n"
        "elif 'ACTIVE_RUN_OUT' in globals() and ACTIVE_RUN_OUT is not None:\n"
        "    summary_bundle = ACTIVE_RUN_OUT['summary']\n"
        "    active_summaries_dir = ACTIVE_RUN_OUT['summaries_dir']\n"
        "else:\n"
        "    fallback_dir = OUTPUT_DIR / 'eval_70/summaries'\n"
        "    if not (fallback_dir / 'oracle_summary.json').is_file():\n"
        "        fallback_dir = OUTPUT_DIR / 'smoke_5/summaries'\n"
        "    summary_bundle = json.loads((fallback_dir / 'oracle_summary.json').read_text())\n"
        "    active_summaries_dir = fallback_dir\n\n"
        "display(Markdown('### 11.1 Rank-1 E1 Reproduction Verification'))\n"
        "df_r1 = pd.DataFrame(summary_bundle['rank1_verification'])\n"
        "display(df_r1)\n"
        "for row in summary_bundle['rank1_verification']:\n"
        "    if row['accuracy_diff_percent'] is not None and abs(row['accuracy_diff_percent']) > 1e-6:\n"
        "        print(f\"WARNING: {row['method']} Rank-1 rescored accuracy differs from saved E1 by {row['accuracy_diff_percent']:+.2f} pp!\")\n"
        "    elif row['exact_match_checked_count']:\n"
        "        print(f\"✓ {row['method'].upper()} Rank-1 reproduces original E1 accuracy ({row['evaluated_rank1_accuracy_percent']:.2f}%, {row['exact_match_agreement_count']}/{row['exact_match_checked_count']} exact agreement).\")\n\n"
        "display(Markdown('### 11.2 Candidate Pool Coverage at Strict $d^*$ ($K \\\\le 5$)'))\n"
        "display(pd.DataFrame(summary_bundle['candidate_coverage']))\n\n"
        "display(Markdown('### 11.3 Selection Method Performance (Deployable Strategies vs. *Diagnostic Oracle Upper Bounds)'))\n"
        "df_comp = pd.DataFrame(summary_bundle['method_comparison'])\n"
        "display(df_comp[['method', 'cohort', 'strategy', 'strategy_type', 'ci_method', 'sample_count', 'correct_count', 'accuracy_percent', 'ci_95_low_percent', 'ci_95_high_percent']])\n\n"
        "if summary_bundle['between_method_comparisons']:\n"
        "    display(Markdown('### 11.4 Paired AB-MEDAL vs. MEDAL Comparisons (Primary Cohort: `matched_ge3` for Oracle@3)'))\n"
        "    display(pd.DataFrame(summary_bundle['between_method_comparisons']))\n\n"
        "display(Markdown('### 11.5 Within-Method Statistical Comparisons & Oracle-Selection Accuracy Gaps (95% Paired Bootstrap CIs)'))\n"
        "display(pd.DataFrame(summary_bundle['within_method_comparisons']))\n\n"
        "display(Markdown('### 11.6 Question Recoverability Breakdown'))\n"
        "display(pd.DataFrame(summary_bundle['recoverability']))\n\n"
        "display(Markdown('### 11.7 Within-Question Pairwise Reward Ranking Accuracy & Reward Calibration'))\n"
        "display(pd.DataFrame(summary_bundle['reward_diagnostics']))\n"
        "display(Markdown('#### Accuracy & Parse Rate by Candidate Reward Rank (1..5)'))\n"
        "display(pd.DataFrame(summary_bundle['rank_breakdown']))\n\n"
        "display(Markdown('### 11.8 Additional Completion NFE Accounting'))\n"
        "display(pd.DataFrame(summary_bundle['nfe_summary']))\n",
    ))

    # Section 12: 4 Prioritized Figures
    cells.append(_cell(
        "sec12_figures_md",
        "markdown",
        "## 12. Prioritized Diagnostic Figures\n"
        "Displays the 4 generated figures in priority order (PNG inline + vector PDFs saved in `summaries/figures/`):\n"
        "1. **Essential**: Oracle vs. Reward-Selected & Deployable Strategies\n"
        "2. **Essential**: Recoverability Breakdown\n"
        "3. **Essential**: Reward Rank vs. Correctness & Within-Question Pairwise Ranking\n"
        "4. **Useful**: Accuracy vs. Total NFEs (distinguishing Deployable Strategies from Oracle Upper Bounds)",
    ))
    cells.append(_cell(
        "sec12_figures_code",
        "code",
        "from IPython.display import Image, Markdown, display\n\n"
        "fig_dir = active_summaries_dir / 'figures'\n"
        "ordered_figs = [\n"
        "    ('fig1_oracle_vs_reward_accuracy', 'Fig 1 (Essential): Oracle vs. Reward-Selected & Deployable Strategies'),\n"
        "    ('fig2_recoverability_breakdown', 'Fig 2 (Essential): Question Recoverability Breakdown'),\n"
        "    ('fig3_reward_rank_vs_correctness', 'Fig 3 (Essential): Reward Rank vs. Correctness & Pairwise Ranking'),\n"
        "    ('fig4_accuracy_vs_nfes', 'Fig 4 (Useful): Accuracy vs. Total NFEs (Deployable vs. Oracle Upper Bounds)'),\n"
        "]\n"
        "for stem, title in ordered_figs:\n"
        "    png_path = fig_dir / f'{stem}.png'\n"
        "    if png_path.is_file():\n"
        "        display(Markdown(f'### {title}'))\n"
        "        display(Image(filename=str(png_path), width=850))\n",
    ))

    # Section 13: Single-Question Deep Dive Inspector
    cells.append(_cell(
        "sec13_inspect_md",
        "markdown",
        "## 13. Single-Question Candidate Pool Inspector\n"
        "Inspect all evaluated candidate states (`1..K`), backed-up $Q_R$, immediate RIG, extracted numerical answers, correctness, and majority votes for any question.",
    ))
    cells.append(_cell(
        "sec13_inspect_code",
        "code",
        "import json\n"
        "import pandas as pd\n"
        "from IPython.display import Markdown, display\n\n"
        "INSPECT_EXAMPLE_IDX = 0\n"
        "INSPECT_EXAMPLE_ID_OVERRIDE = None\n"
        "run_root = active_summaries_dir.parent\n"
        "per_q_df = pd.read_csv(active_summaries_dir / 'oracle_per_question.csv')\n"
        "unique_ex_ids = list(dict.fromkeys(per_q_df['example_id'].tolist()))\n"
        "target_ex_id = INSPECT_EXAMPLE_ID_OVERRIDE or unique_ex_ids[min(INSPECT_EXAMPLE_IDX, len(unique_ex_ids) - 1)]\n\n"
        "display(Markdown(f'### Inspecting Question `{target_ex_id}`'))\n"
        "for m in METHODS:\n"
        "    cand_file = run_root / m / target_ex_id / 'oracle_candidates.json'\n"
        "    if not cand_file.is_file():\n"
        "        continue\n"
        "    rec = json.loads(cand_file.read_text())\n"
        "    qm = rec['question_metrics']\n"
        "    display(Markdown(\n"
        "        f\"**{m.upper()}** | Ref: `{qm['reference_answer']}` | d*={qm['selected_depth']} | \"\n"
        "        f\"O@1={qm['oracle_at_1']} | O@3={qm['oracle_at_3']} | O@<=5={qm['oracle_at_le5']} | \"\n"
        "        f\"Maj(@<=5)={qm['majority_at_le5_predicted_answer']} ({qm['majority_at_le5_exact_match']}) | \"\n"
        "        f\"RandExp={qm['random_expected']:.2f} | PairwiseQ={qm['within_question_pairwise_q_acc']}\"\n"
        "    ))\n"
        "    rows = []\n"
        "    for c in rec['candidates']:\n"
        "        rows.append({\n"
        "            'Rank': c['reward_rank'],\n"
        "            'Node ID': c['node_id'],\n"
        "            'Q_R (Mean)': round(c['mean_reward'], 5),\n"
        "            'Immediate RIG': round(c['immediate_reward'], 5) if c['immediate_reward'] is not None else None,\n"
        "            'Visits': c['visits'],\n"
        "            'Pred Answer': c['predicted_answer'],\n"
        "            'Exact Match': c['exact_match'],\n"
        "            'Reused R1': c['reused_saved_completion'],\n"
        "            'Comp NFEs': c['completion_nfes'],\n"
        "            'Preview': (c['scoring_text'] or '')[-120:].replace('\\n', ' '),\n"
        "        })\n"
        "    display(pd.DataFrame(rows))\n",
    ))

    # Section 14: Drive Sync
    cells.append(_cell(
        "sec14_sync_md",
        "markdown",
        "## 14. Synchronize All Artifacts to Google Drive\n"
        "Explicitly flush and sync all saved CSVs, JSON summaries, per-question candidate records, and publication figures to Google Drive.",
    ))
    cells.append(_cell(
        "sec14_sync_code",
        "code",
        "if IN_COLAB:\n"
        "    from google.colab import drive\n"
        "    drive.flush_and_unmount()\n"
        "    drive.mount('/content/drive')\n"
        "    print('✓ Google Drive synchronized. All oracle@K artifacts safely persisted.')\n"
        "else:\n"
        "    print(f'✓ Local oracle@K artifacts safely saved at: {OUTPUT_DIR}')\n",
    ))

    nb.cells = cells
    nb.metadata = {
        "accelerator": "GPU",
        "colab": {
            "name": "E1_Oracle_At_K_Colab.ipynb",
            "provenance": [],
            "machine_shape": "hm",
            "gpuType": "L4",
        },
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
        },
    }
    return nb


def generate_notebook(output_path: Path = DEFAULT_OUTPUT) -> Path:
    nb = build_oracle_notebook()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        nbf.write(nb, f)
    print(f"Generated {output_path} ({len(nb.cells)} cells)")
    return output_path


if __name__ == "__main__":
    generate_notebook()
