"""Async unit tests for multi-turn rollout, token prefix continuity, and PyTRIO Datum masking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from molopt.chemistry import analyze_molecule
from molopt.data import MolOptTask
from molopt.protocol import derive_continuation_template, parse_tool_call
from molopt.rollout import RolloutConfig, run_task_group_rollout
from molopt.training_utils import assign_group_advantages, build_micro_batches, build_trajectory_datum


class _MockTokenizer:
    """Minimal byte-level reversible tokenizer with ChatML stop token for deterministic tests."""

    eos_token = "<|im_end|>"
    eos_token_id = 256
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens: list[int] = []
        parts = text.split("<|im_end|>")
        for i, part in enumerate(parts):
            tokens.extend(list(part.encode("utf-8")))
            if i < len(parts) - 1:
                tokens.append(self.eos_token_id)
        return tokens

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        buf = bytearray()
        out: list[str] = []
        for tid in token_ids:
            if tid == self.eos_token_id:
                if buf:
                    out.append(buf.decode("utf-8", errors="ignore"))
                    buf.clear()
                if not skip_special_tokens:
                    out.append("<|im_end|>")
            else:
                buf.append(tid)
        if buf:
            out.append(buf.decode("utf-8", errors="ignore"))
        return "".join(out)


@dataclass
class _MockSeq:
    tokens: list[int]
    logprobs: list[float]
    text: str


@dataclass
class _MockSampleResponse:
    sequences: list[_MockSeq]


class _MockSamplingClient:
    """Simulates a 2-turn tool-calling trajectory and a 1-turn failing trajectory."""

    def __init__(self, tokenizer: _MockTokenizer) -> None:
        self.tok = tokenizer
        self.calls: list[tuple[list[int], int]] = []

    async def sample_async(self, prompt, num_samples=1, sampling_params=None, return_text=True):
        del sampling_params, return_text
        prompt_tokens = list(prompt.to_ints())
        self.calls.append((prompt_tokens, num_samples))

        if num_samples == 2:
            # Turn 0 shared prompt -> 2 diverging trajectories in the group
            t0_good = (
                'Let us inspect a fluoro-methoxy analog.\n'
                '<tool_call>{"name": "evaluate_molecule", "arguments": '
                '{"smiles": "COc1ccc(C(=O)Nc2ccc(F)cc2)cc1"}}</tool_call><|im_end|>'
            )
            t0_bad = "No edits needed. <answer>INVALID_SMILES(((</answer><|im_end|>"
            seqs = []
            for idx, txt in enumerate((t0_good, t0_bad)):
                toks = self.tok.encode(txt)
                lps = [-0.25 - 0.05 * idx] * len(toks)
                seqs.append(_MockSeq(tokens=toks, logprobs=lps, text=txt))
            return _MockSampleResponse(sequences=seqs)

        # Turn 1 continuation after RDKit tool observation
        t1_final = "RDKit confirms all targets pass!\n<answer>COc1ccc(C(=O)Nc2ccc(F)cc2)cc1</answer><|im_end|>"
        toks = self.tok.encode(t1_final)
        lps = [-0.15] * len(toks)
        return _MockSampleResponse(sequences=[_MockSeq(tokens=toks, logprobs=lps, text=t1_final)])


def _make_task() -> MolOptTask:
    seed = "CCCCCCOc1ccc(C(=O)Nc2ccc([N+](=O)[O-])cc2)cc1"
    prof = analyze_molecule(seed)
    assert prof.valid and prof.canonical_smiles and prof.qed and prof.logp and prof.sa_score and prof.mw
    return MolOptTask(
        task_id="mock_task_0",
        seed_smiles=prof.canonical_smiles,
        seed_qed=prof.qed,
        seed_logp=prof.logp,
        seed_sa=prof.sa_score,
        seed_mw=prof.mw,
        seed_alerts=prof.alerts,
    )


def test_parse_tool_call_handles_json_and_fences() -> None:
    text = '<think>checking</think><tool_call>\n```json\n{"name": "evaluate_molecule", "arguments": {"smiles": "CCO"}}\n```\n</tool_call>'
    parsed = parse_tool_call(text)
    assert parsed is not None
    assert parsed.name == "evaluate_molecule"
    assert parsed.arguments == {"smiles": "CCO"}


def test_parse_tool_call_handles_qwen35_xml_format() -> None:
    text = (
        "Let us test a methoxy analog.\n"
        "<tool_call>\n"
        "<function=evaluate_molecule>\n"
        "<parameter=smiles>\n"
        "COc1ccc(C(=O)Nc2ccc(F)cc2)cc1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    parsed = parse_tool_call(text)
    assert parsed is not None
    assert parsed.name == "evaluate_molecule"
    assert parsed.arguments == {"smiles": "COc1ccc(C(=O)Nc2ccc(F)cc2)cc1"}


@pytest.mark.asyncio
async def test_multiturn_rollout_prefix_continuity_and_datum_mask() -> None:
    tok = _MockTokenizer()
    client = _MockSamplingClient(tok)
    template = derive_continuation_template(tok, enable_thinking=False)
    task = _make_task()

    group = await run_task_group_rollout(
        sampling_client=client,
        tokenizer=tok,
        template=template,
        task=task,
        group_size=2,
        config=RolloutConfig(max_tool_calls=3, max_tokens_per_turn=256, max_trajectory_tokens=4096),
    )

    assert len(group) == 2
    # Turn 0 shared call (num_samples=2) + Turn 1 forked call for traj 0 (num_samples=1)
    assert len(client.calls) == 2
    assert client.calls[0][1] == 2
    assert client.calls[1][1] == 1

    # Verify strict prefix extension: Turn 1 prompt MUST start with Turn 0 prompt + Turn 0 assistant tokens
    turn0_prompt = client.calls[0][0]
    turn1_prompt = client.calls[1][0]
    assert turn1_prompt[: len(turn0_prompt)] == turn0_prompt

    traj_good, traj_bad = group[0], group[1]
    assert len(traj_good.turns) == 2
    assert traj_good.tool_stats.total_calls == 1
    assert traj_good.reward_breakdown is not None and traj_good.reward_breakdown.strict_success
    assert traj_bad.reward_breakdown is not None and not traj_bad.reward_breakdown.smiles_valid

    # Advantages on full group
    trainable, stats = assign_group_advantages([group])
    assert stats.degenerate_groups == 0
    assert stats.kept_trajectories == 2
    assert traj_good.advantage > 0.0
    assert traj_bad.advantage < 0.0
    assert abs(traj_good.advantage + traj_bad.advantage) < 1e-6

    # Verify Datum right-shift & observation mask invariant
    datum = build_trajectory_datum(traj_good)
    inp_len = len(datum.model_input)
    targets = np.asarray(datum.loss_fn_inputs["target_tokens"].data)
    logprobs = np.asarray(datum.loss_fn_inputs["logprobs"].data)
    advantages = np.asarray(datum.loss_fn_inputs["advantages"].data)

    assert inp_len == len(traj_good.tokens) - 1
    assert len(targets) == len(logprobs) == len(advantages) == inp_len

    # Every non-assistant token (prompt + RDKit tool observation) MUST have 0.0 logprob & 0.0 advantage
    for idx, is_asst in enumerate(traj_good.is_assistant_mask[1:]):
        if not is_asst:
            assert logprobs[idx] == 0.0
            assert advantages[idx] == 0.0
        else:
            assert logprobs[idx] < 0.0
            assert abs(advantages[idx] - traj_good.advantage) < 1e-5

    # Verify micro-batching preserves n_k / N scaling
    micro_batches = build_micro_batches(trainable, max_padded_tokens_per_micro_batch=100)
    assert len(micro_batches) == 2  # Forced split into 2 micro-batches of 1 item each
    for mb in micro_batches:
        assert len(mb) == 1
        adv_arr = np.asarray(mb[0].loss_fn_inputs["advantages"].data)
        nonzero = adv_arr[adv_arr != 0.0]
        assert len(nonzero) > 0
        # Scaled by 1/2
        assert abs(abs(float(nonzero[0])) - abs(traj_good.advantage) * 0.5) < 1e-5
