"""Generator script to build notebooks/gsm8k/E0_Stochastic_Self_Consistency_Colab.ipynb."""

from pathlib import Path
import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "notebooks/gsm8k/E0_Stochastic_Self_Consistency_Colab.ipynb"


def _cell(cell_id: str, kind: str, source: str):
    if kind == "markdown":
        cell = nbf.v4.new_markdown_cell(source)
    elif kind == "code":
        cell = nbf.v4.new_code_cell(source)
    else:
        raise ValueError(f"Unknown cell kind: {kind}")
    cell["id"] = cell_id
    return cell


def build_self_consistency_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(_cell(
        "sc_badge",
        "markdown",
        '<a href="https://colab.research.google.com/github/CooL-Legend/CSCI544-DLM/blob/adi-e2/notebooks/gsm8k/E0_Stochastic_Self_Consistency_Colab.ipynb" target="_parent">'
        '<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a>',
    ))

    cells.append(_cell(
        "sc_intro",
        "markdown",
        "# Compute-Matched Non-Search Stochastic Self-Consistency Baseline (`LLaDA-8B-Instruct`)\n\n"
        "Evaluates search-free stochastic LLaDA confidence decoding (`Stochastic decoding@1` at 256 NFEs and nested `Self-consistency@2/3/4` at 512/768/1,024 NFEs) under approximately matched total NFE budgets against saved **E0**, **MEDAL**, and **AB-MEDAL** results on **500 held-out GSM8K test questions** (2,000 completions, 512,000 sequence NFEs).\n\n"
        "### Protocol & Methodological Guarantees\n"
        "- **Identical Shared Configuration**: Pinned `GSAI-ML/LLaDA-8B-Instruct` (`bfloat16`), identical two-shot decomposition prompt, `gen_length=256`, `steps=256`, `block_length=256` (1 token/forward), early stopping & search disabled, varlen FlashAttention-2 cooperative batching, and exact `Decimal` answer parser.\n"
        "- **Confidence-Based Stochastic Decoding Semantics**: Reuses `commit_from_logits(..., selection_rule='token_probability', temperature=T)` with `float64` Gumbel noise. Because confidence scoring evaluates the probability of the **sampled** token at each masked position, nonzero temperature $T > 0$ affects **both token identity and unmasking order**.\n"
        "- **Isolated Per-Completion RNG Streams**: Completion `(row_id, k)` uses an isolated `torch.Generator` seeded with `completion_seed(row_id, k)`, ensuring reproducibility across batch sizes, interruptions, and resumes.\n"
        "- **Validation Sweep & Temperature Freeze**: Selects $T^* \\in \\{0.5, 0.7, 1.0\\}$ via `Voting@4` accuracy on the 70-question validation cohort (`combined_70`, with `canonical_20` fallback), breaking ties deterministically toward the lower temperature, and freezes $T^*$ in `validation_temperature_selection.json` before test execution.\n"
        "- **Atomic Persistence & Statistical Consistency**: Writes traces, completions, completion markers, and deduplicated ledgers atomically (`mkstemp` + `fsync` + `os.replace`). Paired accuracy intervals use **Bonferroni-combined exact Clopper–Pearson 95% CIs** alongside **exact McNemar** tests and 10k-resample bootstrap CIs.\n",
    ))

    # Section 1: GPU Hardware Check
    cells.append(_cell(
        "sec1_gpu_md",
        "markdown",
        "## 1. Verify GPU Hardware\n"
        "Verify a CUDA GPU supporting `bfloat16` (A100 or L4 with $\\ge 22$ GiB VRAM recommended for batched 8B inference).",
    ))
    cells.append(_cell(
        "sec1_gpu_code",
        "code",
        "import torch\n\n"
        "if not torch.cuda.is_available():\n"
        "    raise RuntimeError('CUDA GPU is required for LLaDA-8B self-consistency inference.')\n"
        "gpu = torch.cuda.get_device_properties(0)\n"
        "vram_gib = gpu.total_memory / (1024 ** 3)\n"
        "print(f'GPU: {gpu.name} | Total VRAM: {vram_gib:.2f} GiB')\n"
        "if vram_gib < 20.0:\n"
        "    raise RuntimeError('Unquantized BF16 LLaDA-8B requires >= 22 GiB VRAM.')\n"
        "if not torch.cuda.is_bf16_supported():\n"
        "    raise RuntimeError('This GPU does not support bfloat16 inference.')\n"
        "print('✓ GPU hardware check passed.')\n",
    ))

    # Section 2: Repo Setup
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
        "Install pinned LLaDA Colab dependencies (`requirements/llada-colab.txt`), editable repository package, and plotting tools.",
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
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'matplotlib', 'pandas'], check=True)\n"
        "    for pkg in [*site.getsitepackages(), site.getusersitepackages()]:\n"
        "        site.addsitedir(pkg)\n"
        "print('✓ Dependencies installed and package paths loaded.')\n",
    ))

    # Section 4: Pre-Flight Unit Tests
    cells.append(_cell(
        "sec4_tests_md",
        "markdown",
        "## 4. Run Pre-Flight Algorithmic & Persistence Unit Tests\n"
        "Verify Gumbel stochastic sampling, per-completion RNG isolation, atomic ledger deduplication, nested prefix metrics, Bonferroni Clopper–Pearson intervals, and baseline join verification before loading 8B weights.",
    ))
    cells.append(_cell(
        "sec4_tests_code",
        "code",
        "import os\n"
        "import subprocess\n"
        "import sys\n\n"
        "env = {**os.environ, 'PYTHONPATH': f\"{REPO_DIR / 'src'}:{REPO_DIR}\"}\n"
        "res = subprocess.run(\n"
        "    [\n"
        "        sys.executable, '-m', 'pytest',\n"
        "        'tests/decoding/test_stochastic_confidence.py',\n"
        "        'tests/tasks/test_self_consistency.py',\n"
        "        'tests/workflows/test_self_consistency_notebook.py',\n"
        "        '-v',\n"
        "    ],\n"
        "    cwd=REPO_DIR, env=env, capture_output=True, text=True,\n"
        ")\n"
        "print(res.stdout)\n"
        "if res.returncode != 0:\n"
        "    print(res.stderr)\n"
        "    raise RuntimeError('Self-consistency pre-flight unit tests failed!')\n"
        "print('✓ All self-consistency pre-flight tests passed.')\n",
    ))

    # Section 5: Mount Drive & Configure Baselines + Output Path
    cells.append(_cell(
        "sec5_drive_md",
        "markdown",
        "## 5. Mount Google Drive & Locate Saved Baseline CSVs (`E0`, `E1`, `Oracle@K`)\n"
        "Auto-discovers your saved `E0`, `E1`, and `Oracle@K` per-question CSVs on Google Drive for paired exact McNemar & Bonferroni Clopper–Pearson comparisons, and sets a dedicated `OUTPUT_DIR` (`results/sc_baseline`).",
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
        "    DRIVE_ROOT = REPO_DIR / '.cache/sc_baseline_eval'\n\n"
        "DRIVE_ROOT.mkdir(parents=True, exist_ok=True)\n"
        "os.environ['HF_HUB_CACHE'] = str(DRIVE_ROOT / 'cache/hub')\n"
        "os.environ['HF_DATASETS_CACHE'] = str(DRIVE_ROOT / 'cache/datasets')\n\n"
        "# Experiment Controls\n"
        "VALIDATION_SPLIT = 'combined_70'     # Preferred 70-question validation cohort ('canonical_20' fallback)\n"
        "VALIDATION_TEMPERATURES = (0.5, 0.7, 1.0)\n"
        "NUM_COMPLETIONS = 4\n"
        "BATCH_SIZE = 4                       # Matches K=4 completions/question cleanly with zero prompt padding\n"
        "COMPACT_TRACE = True\n"
        "RESUME = True\n"
        "TEST_SLICE = None                    # e.g. None for all 500; or (0, 200) first then None to resume 201-500\n\n"
        "OUTPUT_DIR = DRIVE_ROOT / 'results/sc_baseline'\n"
        "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "# Optional explicit CSV overrides if stored outside standard Drive folders:\n"
        "E0_CSV_OVERRIDE = None\n"
        "E1_CSV_OVERRIDE = None\n"
        "ORACLE_CSV_OVERRIDE = None\n\n"
        "def _discover_csv(override, search_patterns):\n"
        "    if override:\n"
        "        return Path(override)\n"
        "    for root in (DRIVE_ROOT, REPO_DIR):\n"
        "        for pat in search_patterns:\n"
        "            matches = sorted(root.glob(pat))\n"
        "            if matches:\n"
        "                return matches[0]\n"
        "    return None\n\n"
        "E0_CSV = _discover_csv(E0_CSV_OVERRIDE, ['**/e0_test_per_question.csv', '**/e0_per_question.csv'])\n"
        "E1_CSV = _discover_csv(E1_CSV_OVERRIDE, ['**/e1_test_per_question.csv', '**/e1_per_question.csv'])\n"
        "ORACLE_CSV = _discover_csv(ORACLE_CSV_OVERRIDE, ['**/test*/summaries/oracle_per_question.csv', '**/oracle_per_question.csv'])\n\n"
        "print(f'Output Directory : {OUTPUT_DIR}')\n"
        "print(f'Validation Split : {VALIDATION_SPLIT} | Temps: {VALIDATION_TEMPERATURES} | K={NUM_COMPLETIONS} | Batch={BATCH_SIZE}')\n"
        "print(f'Discovered E0    : {E0_CSV}')\n"
        "print(f'Discovered E1    : {E1_CSV}')\n"
        "print(f'Discovered Oracle: {ORACLE_CSV}')\n",
    ))

    # Section 6: Load Model
    cells.append(_cell(
        "sec6_model_md",
        "markdown",
        "## 6. Stage & Load Pinned `LLaDA-8B-Instruct` (`bfloat16`)\n"
        "Reuses `load_model` from `self_consistency` (`experiment_0.load_model`) with optional fast Drive → NVMe staging.",
    ))
    cells.append(_cell(
        "sec6_model_code",
        "code",
        "import shutil\n"
        "from pathlib import Path\n"
        "from dlm_project.models.profiles import get_profile\n"
        "from dlm_project.tasks.gsm8k.self_consistency import context, load_model\n\n"
        "profile = get_profile('llada')\n"
        "model_name = profile['repo_id'].split('/')[-1]\n"
        "drive_model_dir = DRIVE_ROOT / 'models' / model_name\n"
        "runtime_model_dir = Path('/content/models') / model_name\n\n"
        "if IN_COLAB and drive_model_dir.is_dir() and not (runtime_model_dir / 'config.json').is_file():\n"
        "    print(f'Copying model weights from Drive to local NVMe: {runtime_model_dir}...')\n"
        "    shutil.copytree(drive_model_dir, runtime_model_dir)\n\n"
        "MODEL_PATH = str(runtime_model_dir if runtime_model_dir.is_dir() else (drive_model_dir if drive_model_dir.is_dir() else profile['repo_id']))\n"
        "probe_ctx = context(stage='dev', temperature=0.7, num_completions=NUM_COMPLETIONS)\n"
        "wrapper = load_model(probe_ctx, model_path=MODEL_PATH, device='cuda', local_files_only=Path(MODEL_PATH).is_dir())\n"
        "print(f\"✓ Loaded pinned LLaDA: {wrapper.identity['repo_id']} @ {wrapper.identity['revision']} on {wrapper.device}\")\n",
    ))

    # Section 7: 5-Question Development Gate & Gumbel Memory Profile
    cells.append(_cell(
        "sec7_dev_md",
        "markdown",
        "## 7. Five-Question Development Gate & `float64` Gumbel Memory Profile\n"
        "Verifies stochastic confidence decoding, isolated RNG seeding, atomic completion writes, compact trace sizes, and `float64` Gumbel memory footprint on the 5 development questions before validation/test inference.",
    ))
    cells.append(_cell(
        "sec7_dev_code",
        "code",
        "import json\n"
        "import pandas as pd\n"
        "from IPython.display import display\n"
        "from dlm_project.tasks.gsm8k.self_consistency import context, run_temperature_stage\n\n"
        "dev_ctx = context(stage='dev', temperature=0.7, num_completions=NUM_COMPLETIONS)\n"
        "dev_res = run_temperature_stage(\n"
        "    wrapper,\n"
        "    dev_ctx,\n"
        "    OUTPUT_DIR,\n"
        "    temperature=0.7,\n"
        "    num_completions=NUM_COMPLETIONS,\n"
        "    batch_size=BATCH_SIZE,\n"
        "    resume=RESUME,\n"
        "    compact_trace=COMPACT_TRACE,\n"
        "    profile_gumbel_memory=True,\n"
        ")\n"
        "print('Gumbel Memory Profile:', json.dumps(dev_res['gumbel_memory_profile'], indent=2))\n"
        "display(pd.DataFrame(dev_res['report_bundle']['summary']['aggregate']))\n"
        "print('✓ Development gate completed.')\n",
    ))

    # Section 8: Validation Temperature Sweep & Freeze
    cells.append(_cell(
        "sec8_val_md",
        "markdown",
        "## 8. Validation Temperature Sweep (`T in {0.5, 0.7, 1.0}`, `K=4`) & Freeze\n"
        "Evaluates the 70-question validation cohort (`combined_70`, or `canonical_20` if adjusted in Section 5), selects $T^*$ by `Voting@4` accuracy (breaking ties deterministically toward lower $T$), and freezes `validation_temperature_selection.json`.",
    ))
    cells.append(_cell(
        "sec8_val_code",
        "code",
        "import pandas as pd\n"
        "from IPython.display import display\n"
        "from dlm_project.tasks.gsm8k.self_consistency import context, run_validation_sweep\n\n"
        "val_ctx = context(\n"
        "    stage='evaluation',\n"
        "    validation_split=VALIDATION_SPLIT,\n"
        "    num_completions=NUM_COMPLETIONS,\n"
        ")\n"
        "val_res = run_validation_sweep(\n"
        "    wrapper,\n"
        "    val_ctx,\n"
        "    OUTPUT_DIR,\n"
        "    temperatures=VALIDATION_TEMPERATURES,\n"
        "    num_completions=NUM_COMPLETIONS,\n"
        "    batch_size=BATCH_SIZE,\n"
        "    resume=RESUME,\n"
        "    compact_trace=COMPACT_TRACE,\n"
        ")\n"
        "SELECTION_PATH = val_res['selection_path']\n"
        "FROZEN_T = val_res['selection']['selected_temperature']\n"
        "display(pd.DataFrame(val_res['results_by_temperature'])[\n"
        "    [\n"
        "        'temperature', 'validation_split', 'sample_count',\n"
        "        'voting_at_k_correct', 'voting_at_k_accuracy_percent',\n"
        "        'canonical_20_voting_at_k_accuracy_percent',\n"
        "        'oracle_at_k_accuracy_percent', 'voting_parse_rate_percent', 'is_selected',\n"
        "    ]\n"
        "])\n"
        "print(f'✓ Frozen test temperature: T* = {FROZEN_T:g} ({SELECTION_PATH})')\n",
    ))

    # Section 9: 500-Question Held-Out Test Evaluation
    cells.append(_cell(
        "sec9_test_md",
        "markdown",
        "## 9. Held-Out 500-Question Test Experiment (`K=4`, 2,000 Completions / 512,000 NFEs)\n"
        "Loads the frozen temperature $T^*$ from `validation_temperature_selection.json`, runs nested-prefix stochastic decoding across the 500 held-out GSM8K questions with immediate atomic writes & ledger deduplication, and joins saved E0/E1/Oracle results.",
    ))
    cells.append(_cell(
        "sec9_test_code",
        "code",
        "from dlm_project.tasks.gsm8k.self_consistency import context, run_temperature_stage\n\n"
        "SELECTION_FILE = OUTPUT_DIR / 'validation_temperature_selection.json'\n"
        "test_ctx = context(\n"
        "    stage='test',\n"
        "    selection_file=SELECTION_FILE,\n"
        "    num_completions=NUM_COMPLETIONS,\n"
        "    sample_slice=TEST_SLICE,\n"
        ")\n"
        "TEST_RES = run_temperature_stage(\n"
        "    wrapper,\n"
        "    test_ctx,\n"
        "    OUTPUT_DIR,\n"
        "    temperature=test_ctx['temperature'],\n"
        "    num_completions=NUM_COMPLETIONS,\n"
        "    batch_size=BATCH_SIZE,\n"
        "    resume=RESUME,\n"
        "    compact_trace=COMPACT_TRACE,\n"
        "    profile_resources=True,\n"
        "    e0_per_question_path=E0_CSV,\n"
        "    e1_per_question_path=E1_CSV,\n"
        "    oracle_per_question_path=ORACLE_CSV,\n"
        ")\n"
        "print(f\"✓ Held-out test evaluation complete -> {TEST_RES['summaries_dir']}\")\n",
    ))

    # Section 10: Statistical Analysis, Disagreement Diagnostics & Compute-Matched Comparisons
    cells.append(_cell(
        "sec10_stats_md",
        "markdown",
        "## 10. Quantitative Results, Selection Diagnostics & Statistical Comparisons\n"
        "Displays all aggregate tables, individual completion slot accuracies, correct-completion counts, compute-matched comparison vs. E0 / MEDAL / AB-MEDAL, and paired exact McNemar + Bonferroni exact Clopper–Pearson / bootstrap 95% confidence intervals.",
    ))
    cells.append(_cell(
        "sec10_stats_code",
        "code",
        "import json\n"
        "import pandas as pd\n"
        "from IPython.display import Markdown, display\n\n"
        "SUMMARIES_DIR = TEST_RES['summaries_dir'] if 'TEST_RES' in globals() else (OUTPUT_DIR / 'summaries')\n"
        "SUMMARY_BUNDLE = json.loads((SUMMARIES_DIR / 'sc_test_summary.json').read_text()) if (SUMMARIES_DIR / 'sc_test_summary.json').is_file() else json.loads((SUMMARIES_DIR / 'summary.json').read_text())\n\n"
        "display(Markdown('### 10.1 Nested Self-Consistency Summary ($K \\\\in \\\\{1,2,3,4\\\\}$)'))\n"
        "display(pd.DataFrame(SUMMARY_BUNDLE['aggregate']))\n\n"
        "display(Markdown('### 10.2 Individual Completion Slot Accuracy (`c0..c3`)'))\n"
        "display(pd.DataFrame(SUMMARY_BUNDLE['individual_slots']))\n\n"
        "display(Markdown('### 10.3 Distribution of Correct Completions per Question'))\n"
        "display(pd.DataFrame(SUMMARY_BUNDLE['correct_distribution']))\n\n"
        "display(Markdown('### 10.4 Compute-Matched Comparison vs. E0, MEDAL, and AB-MEDAL'))\n"
        "display(pd.DataFrame(SUMMARY_BUNDLE['compute_matched_comparison']))\n\n"
        "if SUMMARY_BUNDLE['paired_tests']:\n"
        "    display(Markdown('### 10.5 Paired Statistical Tests (Exact McNemar + Bonferroni Clopper–Pearson 95% CI)'))\n"
        "    display(pd.DataFrame(SUMMARY_BUNDLE['paired_tests']))\n"
        "else:\n"
        "    print('No saved per-question baseline CSVs joined; supply E0_CSV/E1_CSV/ORACLE_CSV in Section 5 or re-run --report-only.')\n",
    ))

    # Section 11: Figures & Experiment Report
    cells.append(_cell(
        "sec11_figs_md",
        "markdown",
        "## 11. Publication Figures & Experiment Report\n"
        "Displays all 3 saved figures (`PNG` inline + vector `PDF` in `summaries/figures/`) and renders `summaries/report.md`.",
    ))
    cells.append(_cell(
        "sec11_figs_code",
        "code",
        "from IPython.display import Image, Markdown, display\n\n"
        "fig_dir = SUMMARIES_DIR / 'figures'\n"
        "for stem, title in [\n"
        "    ('fig1_accuracy_vs_total_nfes', 'Figure 1: Accuracy vs. Total NFEs (Compute-Matched Comparison)'),\n"
        "    ('fig2_oracle_vs_voting_accuracy', 'Figure 2: Oracle@K vs. Voting@K and Expected Random Selection'),\n"
        "    ('fig3_correct_completions_distribution', 'Figure 3: Distribution of Correct Completions per Question'),\n"
        "]:\n"
        "    p = fig_dir / f'{stem}.png'\n"
        "    if p.is_file():\n"
        "        display(Markdown(f'### {title}'))\n"
        "        display(Image(filename=str(p), width=850))\n\n"
        "report_path = SUMMARIES_DIR / 'report.md'\n"
        "if report_path.is_file():\n"
        "    display(Markdown('---'))\n"
        "    display(Markdown(report_path.read_text()))\n",
    ))

    # Section 12: Drive Sync
    cells.append(_cell(
        "sec12_sync_md",
        "markdown",
        "## 12. Flush & Synchronize Google Drive\n"
        "Ensures all completion JSONLs, CSVs, vector PDFs, and report files are persisted cleanly to Google Drive.",
    ))
    cells.append(_cell(
        "sec12_sync_code",
        "code",
        "if IN_COLAB:\n"
        "    from google.colab import drive\n"
        "    drive.flush_and_unmount()\n"
        "    drive.mount('/content/drive')\n"
        "    print('✓ Google Drive flushed and synchronized.')\n"
        "else:\n"
        "    print(f'✓ Local artifacts safely stored in: {OUTPUT_DIR}')\n",
    ))

    nb.cells = cells
    nb.metadata = {
        "accelerator": "GPU",
        "colab": {
            "name": "E0_Stochastic_Self_Consistency_Colab.ipynb",
            "provenance": [],
            "machine_shape": "hm",
            "gpuType": "A100",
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
    nb = build_self_consistency_notebook()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        nbf.write(nb, f)
    print(f"Generated {output_path} ({len(nb.cells)} cells)")
    return output_path


if __name__ == "__main__":
    generate_notebook()
