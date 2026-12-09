"""Tool protocol, prompt rendering, and prefix-preserving continuation for MolOpt-Agent.

Follows PyTRIO ReTool / Search-R1 token continuity rules:
- Initial prompt is rendered via the model's native chat template + tool schema.
- Subsequent turns NEVER decode and re-tokenize historical assistant completions.
  Instead, exact turn-continuation tokens (assistant closer + tool observation +
  next assistant generation prompt) are appended directly after the real sampler
  token IDs so rollout old logprobs align 1-to-1 with training Datum tokens.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from molopt.data import MolOptTask

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "evaluate_molecule",
            "description": (
                "Validate a candidate SMILES string with RDKit, calculate medicinal chemistry "
                "properties (QED, LogP, SA Score, MW, TPSA, Lipinski violations, PAINS/Brenk "
                "structural alerts), and compare against the seed molecule (Tanimoto similarity, "
                "delta QED, and constraint checks)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "Candidate single-fragment SMILES string to evaluate.",
                    }
                },
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_molecules",
            "description": (
                "Compare any two candidate SMILES strings using RDKit ECFP4 Tanimoto similarity, "
                "Murcko scaffold similarity, Maximum Common Substructure (MCS) ratio, and property deltas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles_a": {"type": "string", "description": "Reference SMILES string."},
                    "smiles_b": {"type": "string", "description": "Comparison SMILES string."},
                },
                "required": ["smiles_a", "smiles_b"],
            },
        },
    },
]

DOCK_MOLECULE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "dock_molecule",
        "description": (
            "Generate a 3D conformer with RDKit and run AutoDock Vina 3D protein-ligand docking "
            "into the target protein binding pocket. Returns binding affinity (kcal/mol, more negative "
            "is stronger), delta docking score vs seed, ligand efficiency, plus full physicochemical "
            "(QED, LogP, SA, MW, alerts) and constraint checks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "smiles": {
                    "type": "string",
                    "description": "Candidate single-fragment SMILES string to dock into the target pocket.",
                }
            },
            "required": ["smiles"],
        },
    },
}


DOCK_MOLECULE_POCKET_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "dock_molecule",
        "description": (
            "Generate a 3D conformer with RDKit, run AutoDock Vina 3D protein-ligand docking "
            "into the target protein binding pocket, and analyze 3D residue-level pocket interactions. "
            "Returns binding affinity (kcal/mol, more negative is stronger), delta docking score vs seed, "
            "ligand efficiency, `pocket_3d` (H-bond residues, hinge MET769 status, hydrophobic/back-pocket "
            "subsites, steric clashes, and burial fraction), plus full 2D properties and constraint checks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "smiles": {
                    "type": "string",
                    "description": "Candidate single-fragment SMILES string to dock into the target pocket.",
                }
            },
            "required": ["smiles"],
        },
    },
}


def get_tool_schemas(task: MolOptTask, *, pocket_feedback: bool = False) -> list[dict[str, Any]]:
    """Return tool schemas matching the task mode (2D RDKit vs 3D Vina docking)."""
    if task.is_docking_task:
        dock_schema = DOCK_MOLECULE_POCKET_SCHEMA if pocket_feedback else DOCK_MOLECULE_SCHEMA
        return [TOOL_SCHEMAS[0], dock_schema, TOOL_SCHEMAS[1]]
    return list(TOOL_SCHEMAS)


SYSTEM_PROMPT_TOOL_USE = """You are an expert medicinal chemist optimizing lead compounds for drug discovery.
Your task is to iteratively modify a starting seed molecule (SMILES) to satisfy all target drug-likeness, physicochemical, structural-similarity, and safety criteria.

Workflow rules:
1. You have access to RDKit chemistry tools (`evaluate_molecule`, `compare_molecules`). The seed molecule's properties are already given in the prompt—do NOT waste a tool call re-evaluating the unmodified seed; propose your first concrete structural edit right away and test it with `evaluate_molecule`.
2. Keep each turn's reasoning concise (2-4 sentences) and call at most ONE tool per turn. After receiving the tool observation, analyze what improved and what still violates constraints, then propose targeted medicinal chemistry edits (e.g., removing PAINS/Brenk alerts, shortening lipophilic chains, bioisosteric replacement, trimming excess MW while preserving the core scaffold).
3. Do NOT copy the seed molecule unchanged, and do NOT output an unrelated molecule with low Tanimoto similarity.
4. Once all targets pass—or immediately when tool budget reaches 0—stop calling tools and output your best canonical SMILES strictly inside `<answer>SMILES</answer>` tags with NO tool call in that turn."""

SYSTEM_PROMPT_DOCKING_TOOL_USE = """You are an expert structure-based medicinal chemist optimizing lead compounds against a real protein binding pocket.
Your task is to iteratively modify a starting seed molecule (SMILES) to achieve strong 3D binding affinity (AutoDock Vina docking score) while simultaneously satisfying drug-likeness (QED), molecular weight (MW <= 500 Da), lipophilicity (LogP), synthetic accessibility (SA), scaffold similarity (Tanimoto), and zero PAINS/Brenk alerts.

Workflow rules:
1. You have `dock_molecule` (runs 3D AutoDock Vina docking AND returns all 2D properties/checks in one call), `evaluate_molecule` (instant 2D check), and `compare_molecules`. The seed's baseline docking score and properties are already provided—do NOT re-dock the unmodified seed; propose your first concrete edit and test it with `dock_molecule` right away.
2. Keep each turn concise (2-4 sentences) and call at most ONE tool per turn. Improve binding affinity via complementary H-bond donors/acceptors, compact heteroaromatic ring interactions, or rigidifying flexible linkers—do NOT blindly add bulky hydrophobic groups that bloat MW > 500 Da or ruin QED/LogP.
3. Do NOT copy the seed molecule unchanged, and preserve the core scaffold so Tanimoto similarity stays above the threshold.
4. Once all docking and drug-likeness targets pass—or immediately when tool budget reaches 0—stop calling tools and output your best canonical SMILES strictly inside `<answer>SMILES</answer>` tags with NO tool call in that turn."""

SYSTEM_PROMPT_DOCKING_POCKET_FEEDBACK = """You are an expert structure-based medicinal chemist optimizing lead compounds against a real protein binding pocket using 3D interaction feedback.
Your task is to iteratively modify a starting seed molecule (SMILES) to achieve strong 3D binding affinity (AutoDock Vina docking score) while simultaneously satisfying drug-likeness (QED), molecular weight (MW <= 500 Da), lipophilicity (LogP), synthetic accessibility (SA), scaffold similarity (Tanimoto), and zero PAINS/Brenk alerts.

Workflow rules:
1. You have `dock_molecule` (runs 3D AutoDock Vina docking AND returns `pocket_3d` residue-level 3D interaction feedback plus all 2D properties/checks in one call), `evaluate_molecule` (instant 2D check), and `compare_molecules`. The seed's baseline docking score and properties are already provided—do NOT re-dock the unmodified seed; propose your first concrete edit and test it with `dock_molecule` right away.
2. Keep each turn concise (2-4 sentences) and call at most ONE tool per turn. Actively use `pocket_3d` diagnostics to guide your next edit: establish a hinge H-bond (e.g., MET769) or polar anchor if missing, occupy vacant back-pocket/hydrophobic subsites with compact groups, relieve any steric clashes, and adjust solvent-front substituents to polish QED/LogP/SA without exceeding MW 500 Da.
3. Do NOT copy the seed molecule unchanged, and preserve the core scaffold so Tanimoto similarity stays above the threshold.
4. Once all docking and drug-likeness targets pass—or immediately when tool budget reaches 0—stop calling tools and output your best canonical SMILES strictly inside `<answer>SMILES</answer>` tags with NO tool call in that turn."""

SYSTEM_PROMPT_TEXT_ONLY = """You are an expert medicinal chemist optimizing lead compounds for drug discovery.
Modify the starting seed molecule (SMILES) to satisfy all target drug-likeness, physicochemical, structural-similarity, and safety criteria.
Do NOT copy the seed molecule unchanged, and preserve the core scaffold so Tanimoto similarity stays above the required threshold.
Briefly explain your medicinal chemistry edits, then output ONLY your final SMILES inside `<answer>SMILES</answer>` tags."""

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_XML_FUNCTION_RE = re.compile(r"<function\s*=\s*([a-zA-Z0-9_.-]+)\s*>(.*?)</function>", re.DOTALL | re.IGNORECASE)
_XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([a-zA-Z0-9_.-]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_SENTINEL_ASSISTANT = "__MOLOPT_ASSISTANT_SENTINEL__"
_SENTINEL_OBS = "__MOLOPT_TOOL_OBS_SENTINEL__"


@dataclass(frozen=True)
class ParsedToolCall:
    """Parsed structured tool invocation from an assistant turn."""

    name: str
    arguments: dict[str, Any]
    raw_text: str


@dataclass(frozen=True)
class ContinuationTemplate:
    """Exact token/text boundary templates derived from the model's chat template."""

    assistant_closer: str
    tool_prefix: str
    tool_suffix: str
    stop_strings: tuple[str, ...]
    stop_token_ids: tuple[int, ...]


def format_task_user_prompt(task: MolOptTask, max_tool_calls: int, allow_tools: bool = True) -> str:
    """Render the user prompt describing the seed molecule and optimization targets."""
    alerts_text = ", ".join(task.seed_alerts) if task.seed_alerts else "None"
    if task.is_docking_task and task.target_docking is not None:
        target_label = task.docking_target_name or task.docking_target or "target protein"
        seed_dock_str = f"{task.seed_docking:.2f} kcal/mol" if task.seed_docking is not None else "N/A"
        budget_line = (
            f"- Tool budget: up to {max_tool_calls} RDKit/Vina tool calls before giving `<answer>SMILES</answer>`."
            if allow_tools
            else "- Mode: text-only (no external tools available). Output `<answer>SMILES</answer>` directly."
        )
        return (
            f"Optimize the following lead compound for 3D binding to **{target_label}**:\n"
            f"- Seed SMILES: `{task.seed_smiles}`\n"
            f"- Baseline 3D Docking Score: {seed_dock_str} (more negative = stronger binding)\n"
            f"- Current properties: QED = {task.seed_qed:.3f}, LogP = {task.seed_logp:.2f}, "
            f"SA Score = {task.seed_sa:.2f}, MW = {task.seed_mw:.1f} Da\n"
            f"- Current structural alerts: {alerts_text}\n\n"
            f"Optimization targets (satisfy ALL simultaneously):\n"
            f"- 3D Binding Affinity: AutoDock Vina score <= {task.target_docking:.2f} kcal/mol "
            f"AND at least {task.min_docking_gain:.2f} kcal/mol stronger than seed\n"
            f"- Drug-likeness: QED >= {task.target_qed:.2f} and MW <= {task.max_mw:.0f} Da\n"
            f"- Scaffold retention: Morgan Tanimoto similarity to seed >= {task.min_tanimoto:.2f} (must differ from seed)\n"
            f"- Lipophilicity: {task.logp_min:.1f} <= LogP <= {task.logp_max:.1f}\n"
            f"- Synthetic accessibility: SA Score <= {task.max_sa:.1f} (lower is easier to synthesize)\n"
            f"- Safety: 0 PAINS/Brenk structural alerts\n"
            f"{budget_line}"
        )

    budget_line = (
        f"- Tool budget: up to {max_tool_calls} RDKit tool calls before giving `<answer>SMILES</answer>`."
        if allow_tools
        else "- Mode: text-only (no external tools available). Output `<answer>SMILES</answer>` directly."
    )
    return (
        f"Optimize the following lead compound:\n"
        f"- Seed SMILES: `{task.seed_smiles}`\n"
        f"- Current properties: QED = {task.seed_qed:.3f}, LogP = {task.seed_logp:.2f}, "
        f"SA Score = {task.seed_sa:.2f}, MW = {task.seed_mw:.1f} Da\n"
        f"- Current structural alerts: {alerts_text}\n\n"
        f"Optimization targets (satisfy ALL simultaneously):\n"
        f"- Drug-likeness: QED >= {task.target_qed:.2f} (higher is better)\n"
        f"- Scaffold retention: Morgan Tanimoto similarity to seed >= {task.min_tanimoto:.2f} (must differ from seed)\n"
        f"- Lipophilicity: {task.logp_min:.1f} <= LogP <= {task.logp_max:.1f}\n"
        f"- Synthetic accessibility: SA Score <= {task.max_sa:.1f} (lower is easier to synthesize)\n"
        f"- Safety: 0 PAINS/Brenk structural alerts\n"
        f"{budget_line}"
    )


def _apply_chat_template_safe(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    """Call `tokenizer.apply_chat_template` gracefully across tokenizer versions."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if tools is not None:
        kwargs["tools"] = tools

    # Try passing enable_thinking (supported by Qwen3/3.5); fall back if unsupported.
    try:
        return str(tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs))
    except TypeError:
        kwargs.pop("tools", None) if tools is None else None
        try:
            return str(tokenizer.apply_chat_template(messages, **kwargs))
        except TypeError:
            # Tokenizer does not accept `tools` kwarg; fall back to plain messages.
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            )


def get_stop_sequences(tokenizer: Any) -> list[str]:
    """Return non-empty deduplicated stop strings matching the tokenizer's chat template."""
    candidates: list[str | None] = [getattr(tokenizer, "eos_token", None), "<|im_end|>"]
    return list(dict.fromkeys(tok for tok in candidates if tok))


def build_initial_prompt_tokens(
    tokenizer: Any,
    task: MolOptTask,
    *,
    max_tool_calls: int,
    allow_tools: bool = True,
    enable_thinking: bool = False,
    pocket_feedback: bool = False,
) -> list[int]:
    """Build Turn-0 prompt token IDs using the model's chat template."""
    if allow_tools:
        if task.is_docking_task:
            system_prompt = (
                SYSTEM_PROMPT_DOCKING_POCKET_FEEDBACK if pocket_feedback else SYSTEM_PROMPT_DOCKING_TOOL_USE
            )
        else:
            system_prompt = SYSTEM_PROMPT_TOOL_USE
    else:
        system_prompt = SYSTEM_PROMPT_TEXT_ONLY
    tool_schemas = get_tool_schemas(task, pocket_feedback=pocket_feedback) if allow_tools else None
    user_prompt = format_task_user_prompt(task, max_tool_calls=max_tool_calls, allow_tools=allow_tools)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        prompt_text = _apply_chat_template_safe(
            tokenizer,
            messages,
            tools=tool_schemas,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    else:
        # Fallback for simple/mock tokenizers without a Jinja chat template.
        tool_block = ""
        if allow_tools and tool_schemas:
            tool_block = (
                "\nAvailable tools:\n"
                + json.dumps(tool_schemas, ensure_ascii=False)
                + '\nInvoke a tool using: <tool_call>{"name": "...", "arguments": {...}}</tool_call>\n'
            )
        prompt_text = (
            f"<|im_start|>system\n{system_prompt}{tool_block}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    tokens = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    if not tokens:
        raise ValueError("Rendered initial prompt produced zero tokens.")
    return tokens


def derive_continuation_template(
    tokenizer: Any,
    *,
    enable_thinking: bool = False,
) -> ContinuationTemplate:
    """Inspect `tokenizer.apply_chat_template` once to learn exact tool-response delimiters.

    This guarantees exact prefix extension on multi-turn trajectories without
    re-tokenizing previous assistant generations.
    """
    stop_strings = tuple(get_stop_sequences(tokenizer))
    stop_ids: list[int] = []
    for s in stop_strings:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            stop_ids.append(int(ids[0]))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and eos_id not in stop_ids:
        stop_ids.append(eos_id)

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        probe_messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {"role": "assistant", "content": _SENTINEL_ASSISTANT},
            {"role": "tool", "name": "evaluate_molecule", "content": _SENTINEL_OBS},
        ]
        try:
            rendered = _apply_chat_template_safe(
                tokenizer,
                probe_messages,
                tools=TOOL_SCHEMAS,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            if _SENTINEL_ASSISTANT in rendered and _SENTINEL_OBS in rendered:
                after_assistant = rendered.split(_SENTINEL_ASSISTANT, 1)[1]
                before_obs, after_obs = after_assistant.split(_SENTINEL_OBS, 1)

                # Separate assistant turn closer (e.g. "<|im_end|>\n") from tool turn prefix.
                assistant_closer = ""
                tool_prefix = before_obs
                for stop in stop_strings:
                    if before_obs.startswith(stop):
                        # Include immediate newline if template puts one right after stop token.
                        rest = before_obs[len(stop) :]
                        if rest.startswith("\n"):
                            assistant_closer = stop + "\n"
                            tool_prefix = rest[1:]
                        else:
                            assistant_closer = stop
                            tool_prefix = rest
                        break

                return ContinuationTemplate(
                    assistant_closer=assistant_closer,
                    tool_prefix=tool_prefix,
                    tool_suffix=after_obs,
                    stop_strings=stop_strings,
                    stop_token_ids=tuple(stop_ids),
                )
        except Exception:  # noqa: BLE001
            pass

    # Clean ChatML fallback (Qwen-compatible)
    return ContinuationTemplate(
        assistant_closer="<|im_end|>\n",
        tool_prefix="<|im_start|>user\n<tool_response>\n",
        tool_suffix="\n</tool_response><|im_end|>\n<|im_start|>assistant\n",
        stop_strings=stop_strings or ("<|im_end|>",),
        stop_token_ids=tuple(stop_ids),
    )


def build_tool_observation_tokens(
    tokenizer: Any,
    template: ContinuationTemplate,
    assistant_tokens: list[int],
    observation_text: str,
) -> list[int]:
    """Encode the exact continuation tokens to append right after `assistant_tokens`.

    Avoids duplicating `<|im_end|>` / EOS if the sampler already included the stop token
    at the tail of `assistant_tokens`.
    """
    closer = template.assistant_closer
    if assistant_tokens and template.stop_token_ids and assistant_tokens[-1] in template.stop_token_ids:
        # Sampler already emitted the stop token; strip the matching leading stop string from closer.
        for stop in template.stop_strings:
            if closer.startswith(stop):
                closer = closer[len(stop) :]
                break

    suffix_text = f"{closer}{template.tool_prefix}{observation_text}{template.tool_suffix}"
    tokens = list(tokenizer.encode(suffix_text, add_special_tokens=False))
    if not tokens:
        raise ValueError("Encoded tool observation continuation is empty.")
    return tokens


def _parse_xml_tool_call(raw: str) -> ParsedToolCall | None:
    """Parse Qwen3.5 native XML tool-call format:
    `<function=name><parameter=key>value</parameter></function>`.
    """
    fn_match = _XML_FUNCTION_RE.search(raw)
    if fn_match is None:
        return None
    name = fn_match.group(1).strip()
    body = fn_match.group(2)
    arguments: dict[str, Any] = {}
    for p_match in _XML_PARAM_RE.finditer(body):
        p_name = p_match.group(1).strip()
        p_val_raw = p_match.group(2).strip()
        # Try JSON decode for structured values; fall back to clean string (important for SMILES)
        if p_val_raw.startswith(("{", "[", '"')) or p_val_raw in ("true", "false", "null"):
            try:
                arguments[p_name] = json.loads(p_val_raw)
                continue
            except json.JSONDecodeError:
                pass
        arguments[p_name] = p_val_raw
    return ParsedToolCall(name=name, arguments=arguments, raw_text=raw)


def parse_tool_call(assistant_text: str) -> ParsedToolCall | None:
    """Parse the first valid `<tool_call>...</tool_call>` from assistant text.

    Supports both:
    - Qwen3.5 native XML format: `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`
    - Qwen3 / OpenAI JSON format: `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`

    Returns None when no tool call tag is present (indicating a final response turn).
    """
    if not assistant_text:
        return None

    visible = _THINK_TAG_RE.sub("", assistant_text)
    matches = _TOOL_CALL_TAG_RE.findall(visible)
    if not matches:
        return None

    raw = matches[0].strip()

    # 1. Qwen3.5 native XML format
    xml_parsed = _parse_xml_tool_call(raw)
    if xml_parsed is not None:
        return xml_parsed

    # 2. JSON format (strip optional markdown code fences inside <tool_call>...</tool_call>)
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        # Attempt recovery of first balanced JSON object inside the tag
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            payload = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return None

    if not isinstance(payload, dict):
        return None

    name = payload.get("name")
    arguments = payload.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None

    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None

    return ParsedToolCall(name=name.strip(), arguments=arguments, raw_text=raw)
