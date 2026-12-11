"""Tests for stochastic Gumbel confidence decoding and per-completion RNG isolation."""

from types import SimpleNamespace
import torch
import pytest

from dlm_project.decoding.baseline import add_gumbel_noise
from dlm_project.decoding.common import commit_from_logits
from dlm_project.tasks.gsm8k import experiment_0 as e0
from dlm_project.tasks.gsm8k.self_consistency import completion_seed


class _DeterministicMarginModel:
    """Mock LLaDA model with close logits so T>0 shifts tokens and unmask order."""

    device = torch.device("cpu")
    config = SimpleNamespace(vocab_size=8, eos_token_id=6)

    def __init__(self):
        self.calls = []

    def __call__(self, ids, attention_mask=None):
        self.calls.append(ids.shape)
        bsz, seqlen = ids.shape
        # Close logits on tokens 1, 2, 3 across positions so Gumbel sampling shifts
        # both winning token identity and proposed token probability (unmask order).
        base = torch.tensor([-8.0, 1.05, 1.00, 0.95, -5.0, -5.0, -6.0, -6.0])
        logits = base.expand(bsz, seqlen, 8).clone()
        pos_offsets = torch.arange(seqlen, dtype=torch.float32) * 0.02
        logits[:, :, 2] += pos_offsets[None, :]
        return SimpleNamespace(logits=logits)


class _SimpleTokenizer:
    eos_token_id = 6
    pad_token_id = 6
    vocab = {
        "[MASK]": 0,
        "42": 1,
        "12": 2,
        "9": 3,
        "####": 4,
        "Ans:": 5,
        "<|endoftext|>": 6,
        "<|eot_id|>": 7,
    }

    def get_vocab(self):
        return dict(self.vocab)

    def convert_ids_to_tokens(self, i):
        inv = {v: k for k, v in self.vocab.items()}
        return inv[int(i)]

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(
            inv[i] for i in ids if (not skip_special_tokens or i not in (0, 6, 7))
        )


def _mock_wrapper():
    model = _DeterministicMarginModel()
    ctx = e0.context(stage="dev", num_samples=1)
    return SimpleNamespace(
        model=model,
        tokenizer=_SimpleTokenizer(),
        mask_id=0,
        device="cpu",
        identity={k: ctx["common"]["model"][k] for k in ("family", "repo_id", "revision")},
        encode_prompt=lambda text: torch.tensor([[5, 4, 1]]),
    )


def test_add_gumbel_noise_generator_determinism():
    logits = torch.tensor([[1.0, 0.9, 0.8, -2.0]], dtype=torch.float32)
    g1 = torch.Generator().manual_seed(101)
    g2 = torch.Generator().manual_seed(101)
    g3 = torch.Generator().manual_seed(202)

    out1 = add_gumbel_noise(logits, 0.7, generator=g1)
    out2 = add_gumbel_noise(logits, 0.7, generator=g2)
    out3 = add_gumbel_noise(logits, 0.7, generator=g3)

    assert out1.dtype == torch.float64
    assert torch.equal(out1, out2)
    assert not torch.equal(out1, out3)
    assert torch.equal(add_gumbel_noise(logits, 0.0, generator=g3), logits)


def test_commit_from_logits_dual_effect_on_token_and_order():
    # Two positions with slightly different top-token distributions; nonzero T can flip
    # BOTH which token is proposed AND which position wins confidence unmasking.
    logits = torch.tensor([
        [-10.0, 0.0, 0.0, 0.0],   # prompt
        [-10.0, 2.0, 1.9, 1.8],   # pos 1
        [-10.0, 2.05, 1.95, 1.85],  # pos 2
        [-10.0, 1.9, 1.89, 1.88],   # pos 3
    ])
    positions = torch.tensor([1, 2, 3])
    outcomes = set()
    for seed in range(1, 25):
        state = torch.tensor([[1, 0, 0, 0]], dtype=torch.long)
        gen = torch.Generator().manual_seed(seed)
        actions, _ = commit_from_logits(
            state, logits, 1, 0, positions, 1,
            selection_rule="token_probability", temperature=1.0, generator=gen,
        )
        act = actions[0]
        outcomes.add((act["output_position"], act["token_id"]))

    distinct_positions = {p for p, _ in outcomes}
    distinct_tokens = {t for _, t in outcomes}
    assert len(distinct_positions) >= 2, "T > 0 should alter unmasking order under token_probability"
    assert len(distinct_tokens) >= 2, "T > 0 should alter sampled token identity"


def test_decode_states_batch_e0_stochastic_batch_parity_and_validation():
    w_serial = _mock_wrapper()
    w_batch = _mock_wrapper()

    ctx_s = e0.context(stage="dev", num_samples=1)
    ctx_b = e0.context(stage="dev", num_samples=1)
    ctx_s["common"]["generation"] = {"gen_length": 6, "steps": 6, "block_length": 6}
    ctx_b["common"]["generation"] = {"gen_length": 6, "steps": 6, "block_length": 6}

    base_s = e0.prepare(w_serial, ctx_s)[0]
    base_b = e0.prepare(w_batch, ctx_b)[0]

    tasks_s = [
        {**base_s, "completion_index": k, "seed": completion_seed(base_s["example"]["row_id"], k)}
        for k in range(4)
    ]
    tasks_b = [
        {**base_b, "completion_index": k, "seed": completion_seed(base_b["example"]["row_id"], k)}
        for k in range(4)
    ]

    serial_results = [
        e0.decode_states_batch_e0(w_serial, [t], ctx_s, "confidence", temperature=0.8, compact_trace=True)[0]
        for t in tasks_s
    ]
    batched_results = e0.decode_states_batch_e0(
        w_batch, tasks_b, ctx_b, "confidence", temperature=0.8, compact_trace=True
    )

    assert len(serial_results) == len(batched_results) == 4
    tokens_seen = set()
    traces_seen = set()
    for rs, rb in zip(serial_results, batched_results):
        tok_s = rs[1].token_ids.tolist()
        tok_b = rb[1].token_ids.tolist()
        assert tok_s == tok_b
        assert rs[1].trace == rb[1].trace
        assert len(rb[1].trace) == 6
        assert all(ev["stage"] == "commit" for ev in rb[1].trace)
        tokens_seen.add(tuple(tok_b[0]))
        traces_seen.add(tuple((ev["output_position"], ev["token_id"]) for ev in rb[1].trace))

    # Distinct completion seeds produce genuinely distinct trajectories.
    assert len(tokens_seen) >= 2
    assert len(traces_seen) >= 2

    with pytest.raises(ValueError, match="nonnegative"):
        e0.decode_states_batch_e0(w_batch, tasks_b[:1], ctx_b, "confidence", temperature=-0.1)
    with pytest.raises(ValueError, match="nonnegative"):
        e0.decode_states_batch_e0(w_batch, tasks_b[:1], ctx_b, "confidence", temperature=float("nan"))
