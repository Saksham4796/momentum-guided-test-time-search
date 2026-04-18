from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Iterable, Sequence

STEP_TAG_RE = re.compile(r"<step>\s*(.*?)\s*(?:</step>|$)", re.IGNORECASE | re.DOTALL)
FINAL_TAG_RE = re.compile(r"<final>\s*(.*?)\s*(?:</final>|$)", re.IGNORECASE | re.DOTALL)
FINAL_ANSWER_RE = re.compile(r"(?:final answer|final|answer)\s*[:=]\s*(.+)", re.IGNORECASE)
GSM8K_ANSWER_RE = re.compile(r"####\s*([^\n]+)")
NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")
BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")
SHORT_FINAL_RE = re.compile(
    r"^\s*\$?\s*-?\d[\d,]*\.?\d*\s*(?:dollars?|minutes?|cups?|eggs?|meters?|bolts?)?\.?\s*$",
    re.IGNORECASE,
)
SPECIAL_TOKEN_RE = re.compile(r"<\|[^>]+?\|>")
SPEAKER_RE = re.compile(r"(?im)\b(?:assistant|user|system|human)\s*:\s*")
CODE_FENCE_RE = re.compile(r"```(?:xml|text|json)?|```", re.IGNORECASE)
WORD_RE = re.compile(r"\w+")


@dataclass
class SearchResult:
    algorithm: str
    problem_id: int
    problem: str
    reasoning_steps: list[str]
    final_text: str
    final_answer: str | None
    score: float
    total_tokens_generated: int
    wall_clock_time: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedGeneration:
    kind: str
    content: str
    rendered_text: str
    final_answer: str | None
    raw_text: str


def build_reasoning_prompt(problem: str, steps: Sequence[str]) -> str:
    lines = [
        "You are solving a GSM8K math word problem.",
        "Return exactly one XML block and nothing else.",
        "Use `<step>...</step>` for the next reasoning chunk.",
        "Use `<final>...</final>` when the answer is known.",
        "Inside `<final>`, write only the final number.",
        "Do not repeat previous steps.",
        "Each `<step>` should contain 1-2 short calculations or deductions that move the solution forward.",
        "Do not restate the problem; each `<step>` must compute or infer a new quantity.",
        "Only use `<final>` after the needed calculations are complete.",
        "Example step output: `<step>After breakfast, 16 - 3 = 13 eggs remain; after baking, 13 - 4 = 9 eggs remain.</step>`",
        "Example final output: `<final>18</final>`",
        "",
        f"Problem: {problem}",
        "",
        "Reasoning so far:",
    ]

    if steps:
        for index, step in enumerate(steps, start=1):
            lines.append(f"Step {index}: {step}")
    else:
        lines.append("No reasoning steps yet.")

    lines.extend(["", "Your output:"])
    return "\n".join(lines)


def build_cached_search_preamble(problem: str) -> str:
    lines = [
        "You are solving a GSM8K math word problem.",
        "You will emit one XML block at a time.",
        "Use `<step>...</step>` for the next reasoning block.",
        "Use `<final>...</final>` when the answer is known.",
        "Inside `<final>`, write only the final number.",
        "Do not repeat earlier reasoning blocks.",
        "",
        f"Problem: {problem}",
        "",
        "Reasoning transcript:",
    ]
    return "\n".join(lines)


def build_cached_next_block_prompt() -> str:
    return "\nNext reasoning block. Reply with exactly one XML block and nothing else:\n"


def build_cached_final_block_prompt() -> str:
    return "\nReturn the final answer now. Reply with exactly one XML block using <final>...</final> and only the final number:\n"


def build_final_answer_prompt(problem: str, steps: Sequence[str]) -> str:
    lines = [
        "You are solving a GSM8K math word problem.",
        "Use the problem and the reasoning so far to compute the final answer.",
        "Return exactly one XML block and nothing else.",
        "Use `<final>...</final>` and write only the final number inside it.",
        "",
        f"Problem: {problem}",
        "",
        "Reasoning so far:",
    ]

    if steps:
        for index, step in enumerate(steps, start=1):
            lines.append(f"Step {index}: {step}")
    else:
        lines.append("No reasoning steps yet.")

    lines.extend(["", "Your output:"])
    return "\n".join(lines)


def render_reasoning_trace(problem: str, steps: Sequence[str]) -> str:
    lines = [f"Problem: {problem}", "Reasoning:"]
    lines.extend(f"Step {index}: {step}" for index, step in enumerate(steps, start=1))
    return "\n".join(lines)


def clean_step_text(text: str) -> str:
    cleaned = SPECIAL_TOKEN_RE.sub(" ", text)
    cleaned = CODE_FENCE_RE.sub(" ", cleaned)
    cleaned = SPEAKER_RE.sub(" ", cleaned)
    return " ".join(cleaned.strip().split())


def _token_set(text: str) -> set[str]:
    return set(WORD_RE.findall(clean_step_text(text).lower()))


def _extract_tag_content(text: str, tag: str) -> str | None:
    lowered = text.lower()
    open_tag = f"<{tag}>"
    close_tag = f"</{tag}>"
    start = lowered.find(open_tag)
    if start == -1:
        return None

    content_start = start + len(open_tag)
    candidate_endings = [
        lowered.find(close_tag, content_start),
        lowered.find("<step>", content_start),
        lowered.find("<final>", content_start),
    ]
    valid_endings = [index for index in candidate_endings if index != -1]
    content_end = min(valid_endings) if valid_endings else len(text)
    return text[content_start:content_end]


def is_redundant_step(existing_steps: Sequence[str], candidate_step: str, similarity_threshold: float = 0.8) -> bool:
    candidate_clean = clean_step_text(candidate_step).lower()
    if not candidate_clean:
        return True

    candidate_tokens = _token_set(candidate_clean)
    for existing in existing_steps:
        existing_clean = clean_step_text(existing).lower()
        if candidate_clean == existing_clean:
            return True

        existing_tokens = _token_set(existing_clean)
        if not candidate_tokens or not existing_tokens:
            continue
        union = candidate_tokens | existing_tokens
        if not union:
            continue
        similarity = len(candidate_tokens & existing_tokens) / len(union)
        if similarity >= similarity_threshold:
            return True

    return False


def parse_generation(text: str) -> ParsedGeneration:
    cleaned = clean_step_text(text)

    final_tag_content = _extract_tag_content(cleaned, "final")
    if final_tag_content is not None:
        content = clean_step_text(final_tag_content)
        final_answer = extract_prediction(content)
        rendered_text = f"Final answer: {content}" if content else "Final answer:"
        return ParsedGeneration("final", content, rendered_text, final_answer, cleaned)

    step_tag_content = _extract_tag_content(cleaned, "step")
    if step_tag_content is not None:
        content = clean_step_text(step_tag_content)
        return ParsedGeneration("step", content, content, None, cleaned)

    boxed_match = BOXED_RE.search(cleaned)
    if boxed_match:
        content = clean_step_text(boxed_match.group(1))
        final_answer = extract_prediction(content)
        rendered_text = f"Final answer: {content}" if content else "Final answer:"
        return ParsedGeneration("final", content, rendered_text, final_answer, cleaned)

    answer_match = FINAL_ANSWER_RE.search(cleaned)
    if answer_match:
        content = clean_step_text(answer_match.group(1))
        final_answer = extract_prediction(content)
        rendered_text = f"Final answer: {content}" if content else clean_step_text(cleaned)
        return ParsedGeneration("final", content or cleaned, rendered_text, final_answer, cleaned)

    if cleaned and SHORT_FINAL_RE.fullmatch(cleaned):
        final_answer = extract_prediction(cleaned)
        rendered_text = f"Final answer: {cleaned}"
        return ParsedGeneration("final", cleaned, rendered_text, final_answer, cleaned)

    if cleaned:
        return ParsedGeneration("step", cleaned, cleaned, None, cleaned)

    return ParsedGeneration("unknown", "", "", None, cleaned)


def looks_complete(step: str) -> bool:
    return parse_generation(step).kind == "final"


def extract_prediction(text: str) -> str | None:
    final_tag_match = FINAL_TAG_RE.search(text)
    if final_tag_match:
        return extract_prediction(final_tag_match.group(1))

    final_match = FINAL_ANSWER_RE.search(text)
    if final_match:
        candidate = final_match.group(1)
        numbers = NUMBER_RE.findall(candidate)
        if numbers:
            return numbers[-1]
        stripped = candidate.strip()
        return stripped or None

    boxed_match = BOXED_RE.search(text)
    if boxed_match:
        return extract_prediction(boxed_match.group(1))

    numbers = NUMBER_RE.findall(text)
    if numbers:
        return numbers[-1]
    return None


def extract_gsm8k_answer(answer_text: str) -> str | None:
    match = GSM8K_ANSWER_RE.search(answer_text)
    if match:
        candidate = match.group(1)
        numbers = NUMBER_RE.findall(candidate)
        if numbers:
            return numbers[-1]
        stripped = candidate.strip()
        return stripped or None
    return extract_prediction(answer_text)


def normalize_answer(value: str | None) -> str | None:
    if value is None:
        return None

    cleaned = value.strip()
    cleaned = cleaned.replace(",", "")
    cleaned = cleaned.replace("$", "")
    cleaned = cleaned.rstrip(".")

    if not cleaned:
        return None

    try:
        decimal = Decimal(cleaned)
    except InvalidOperation:
        return cleaned.lower()

    normalized = format(decimal, "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"


def answers_match(prediction: str | None, gold: str | None) -> bool:
    return normalize_answer(prediction) == normalize_answer(gold)


def deduplicate_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered
