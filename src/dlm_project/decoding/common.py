"""Shared fixed-length sampling and completion of partially masked outputs."""

import math

import torch

from dlm_project.decoding.baseline import add_gumbel_noise, get_num_transfer_tokens
from dlm_project.decoding.decoder_result import DecodeResult
from dlm_project.decoding.signals import masked_state_signals


def validate_generation(*, gen_length, steps, block_length, temperature, seed=1):
    for name, value in (("gen_length", gen_length), ("steps", steps),
                        ("block_length", block_length)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if gen_length % block_length or steps > gen_length or steps % (gen_length // block_length):
        raise ValueError("gen_length must divide into blocks; steps must be <= gen_length "
                         "and divisible by the number of blocks.")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError("temperature must be finite and nonnegative.")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63).")


def validate_prompt(prompt_ids, mask_id, *, allow_batch=False):
    if (not isinstance(prompt_ids, torch.Tensor) or prompt_ids.ndim != 2
            or prompt_ids.shape[0] < 1 or (not allow_batch and prompt_ids.shape[0] != 1)
            or prompt_ids.dtype != torch.long):
        shape = "[B, P] with B >= 1" if allow_batch else "[1, P]"
        raise ValueError(f"prompt_ids must be int64 with shape {shape}.")
    if type(mask_id) is not int or mask_id < 0:
        raise ValueError("mask_id must be a nonnegative integer.")


def initialize_state(prompt_ids, mask_id, gen_length, device, initial_state=None, *,
                     allow_batch=False):
    """Create an output of masks or clone a validated prompt-plus-output state."""
    validate_prompt(prompt_ids, mask_id, allow_batch=allow_batch)
    prompt_len = prompt_ids.shape[1]
    shape = (prompt_ids.shape[0], prompt_len + gen_length)
    if initial_state is None:
        state = torch.full(shape, mask_id, dtype=torch.long, device=device)
        state[:, :prompt_len] = prompt_ids.to(device)
        return state
    if (not isinstance(initial_state, torch.Tensor) or initial_state.dtype != torch.long
            or tuple(initial_state.shape) != shape):
        batch = "B" if allow_batch else "1"
        raise ValueError(f"initial_state must be int64 with shape [{batch}, P + gen_length].")
    if not torch.equal(initial_state[:, :prompt_len].to(prompt_ids.device), prompt_ids):
        raise ValueError("initial_state must preserve the supplied prompt tokens.")
    return initial_state.detach().to(device).clone()


def commit_from_logits(state, logits, prompt_len, mask_id, positions, count, *,
                       selection_rule="token_probability", temperature=0.0,
                       generator=None):
    """One shared serial/batched commitment operation; never invokes the model.

    When temperature > 0 and selection_rule == "token_probability", Gumbel
    sampling affects both the proposed token identity and the unmasking order
    because each position is scored by p_theta(proposed_token | position, state).
    """
    unresolved = torch.nonzero(state[0, prompt_len:] == mask_id, as_tuple=False).flatten() + prompt_len
    signals = masked_state_signals(logits, unresolved)
    positions = positions.to(logits.device)
    local = logits[positions].float().clone()
    if local.shape[-1] < 2 or mask_id >= local.shape[-1]:
        raise ValueError("Model vocabulary must contain mask_id and a legal token.")
    local[:, mask_id] = -torch.inf
    probabilities = local.softmax(dim=-1)
    if not torch.isfinite(probabilities).all():
        raise ValueError("Non-finite model probabilities in masked decoding.")
    shifted = local - local.max(dim=-1, keepdim=True).values
    proposed = add_gumbel_noise(shifted, temperature, generator=generator).argmax(dim=-1)
    proposed_probabilities = probabilities.gather(-1, proposed[:, None]).squeeze(-1)
    if selection_rule == "random_position":
        scores = torch.rand(positions.numel(), device=logits.device, generator=generator)
    elif selection_rule == "token_probability":
        scores = proposed_probabilities
    elif selection_rule == "lowest_entropy":
        scores = -torch.special.entr(probabilities).sum(dim=-1)
    elif selection_rule == "top_two_margin":
        top_two = probabilities.topk(2, dim=-1).values
        scores = top_two[:, 0] - top_two[:, 1]
    else:
        raise ValueError(f"Unknown position selection rule: {selection_rule}")
    chosen = torch.argsort(scores, descending=True, stable=True)[:count]
    state[0, positions[chosen].to(state.device)] = proposed[chosen].to(state.device)
    actions = [{"output_position": int(positions[i].item()) - prompt_len,
                "token_id": int(proposed[i].item()), "selection_score": float(scores[i].item()),
                "token_probability": float(proposed_probabilities[i].item())} for i in chosen.tolist()]
    return actions, signals


@torch.inference_mode()
def decode_masked(model, prompt_ids, mask_id, *, selection_rule, gen_length=256,
                  steps=256, block_length=128, temperature=1.0, seed=1,
                  initial_state=None, on_event=None, generator=None):
    """Sample tokens, then commit the scheduled positions in the active block.

    Scores use float32 probabilities over legal tokens. Gumbel sampling uses
    the original LLaDA helper, with a constant logit shift to avoid overflow.
    Equal position scores prefer the earlier output position. Initial output
    commitments stay fixed; zero-transfer steps consume no model forwards.
    """
    validate_generation(gen_length=gen_length, steps=steps, block_length=block_length,
                        temperature=temperature, seed=seed)
    validate_prompt(prompt_ids, mask_id)
    if selection_rule not in {"random_position", "top_two_margin", "token_probability", "lowest_entropy"}:
        raise ValueError(f"Unknown position selection rule: {selection_rule}")
    device = torch.device(getattr(model, "device", prompt_ids.device))
    if generator is None:
        torch.manual_seed(seed)
    prompt_len = prompt_ids.shape[1]
    state = initialize_state(prompt_ids, mask_id, gen_length, device, initial_state)
    calls, trace, selected_margins = 0, [], []
    num_blocks = gen_length // block_length
    steps_per_block = steps // num_blocks
    for block in range(num_blocks):
        start, end = prompt_len + block * block_length, prompt_len + (block + 1) * block_length
        schedule = get_num_transfer_tokens(state[:, start:end] == mask_id, steps_per_block)
        for step in range(steps_per_block):
            count = int(schedule[0, step].item())
            if count == 0:
                continue
            positions = torch.nonzero(state[0, start:end] == mask_id, as_tuple=False).flatten() + start
            prediction = model(state)
            calls += 1
            actions, signals = commit_from_logits(
                state, prediction.logits[0], prompt_len, mask_id, positions, count,
                selection_rule=selection_rule, temperature=temperature, generator=generator)
            del prediction
            if selection_rule == "top_two_margin":
                selected_margins.extend(action["selection_score"] for action in actions)
            trace.append({"stage": "commit", "block": block, "step": step,
                          "generation_nfes": calls, "actions": actions,
                          "signal_nfe": calls, "signal_extra_nfes": 0, **signals,
                          "remaining_masks": int((state[0, prompt_len:] == mask_id).sum().item())})
            if on_event is not None:
                on_event(trace[-1])
    remaining = int((state[0, prompt_len:] == mask_id).sum().item())
    if remaining:
        raise RuntimeError("The transfer schedule left masked output positions.")
    details = {"seed": seed, "selection_rule": selection_rule, "remaining_masks": remaining,
               "decoding_steps": len(trace), "selected_output_steps": len(trace),
               "batch_size": 1, "state_evaluations": calls}
    if selected_margins:
        details["mean_selected_margin"] = sum(selected_margins) / len(selected_margins)
    return DecodeResult(state, calls, details=details, trace=trace)
