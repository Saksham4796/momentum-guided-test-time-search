from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import argparse
import re
from typing import TYPE_CHECKING, Any

from search_utils import parse_generation

if TYPE_CHECKING:
    from model_utils import ModelBundle


TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize_for_similarity(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def to_ngram_set(tokens: list[str], ngram_size: int) -> set[tuple[str, ...]]:
    if not tokens:
        return set()
    width = min(max(1, ngram_size), len(tokens))
    return {tuple(tokens[index : index + width]) for index in range(len(tokens) - width + 1)}


def jaccard_similarity(text_a: str, text_b: str, ngram_size: int = 1) -> float:
    grams_a = to_ngram_set(tokenize_for_similarity(text_a), ngram_size)
    grams_b = to_ngram_set(tokenize_for_similarity(text_b), ngram_size)
    if not grams_a and not grams_b:
        return 1.0
    union = grams_a | grams_b
    if not union:
        return 1.0
    return len(grams_a & grams_b) / len(union)


def average_pairwise_similarity(texts: list[str], ngram_size: int = 1) -> float:
    if len(texts) < 2:
        return 1.0
    similarities = [jaccard_similarity(left, right, ngram_size) for left, right in combinations(texts, 2)]
    return sum(similarities) / len(similarities)


def divergence_from_rollouts(texts: list[str], ngram_size: int = 1) -> float:
    return 1.0 - average_pairwise_similarity(texts, ngram_size)


@dataclass
class LookaheadEntropyScorer:
    bundle: "ModelBundle"
    alpha: float = 1.0
    rollout_count: int = 3
    rollout_temperature: float = 0.8
    rollout_max_new_tokens: int = 64
    ngram_size: int = 1
    stop_strings: list[str] | None = None

    def score_trajectory(self, new_text: str, parent_cache: Any | None = None) -> tuple[float, dict[str, Any]]:
        from model_utils import DEFAULT_STOP_STRINGS, clone_cache, generate_text, generate_text_with_cache

        stop_strings = self.stop_strings or DEFAULT_STOP_STRINGS
        rollouts: list[str] = []
        rollout_kinds: list[str] = []
        total_tokens_generated = 0

        for _ in range(self.rollout_count):
            if self.bundle.backend == "mlx" and parent_cache is not None:
                generation = generate_text_with_cache(
                    self.bundle,
                    new_text,
                    clone_cache(parent_cache),
                    temperature=self.rollout_temperature,
                    max_new_tokens=self.rollout_max_new_tokens,
                    stop_strings=stop_strings,
                )
            else:
                generation = generate_text(
                    self.bundle,
                    new_text,
                    temperature=self.rollout_temperature,
                    max_new_tokens=self.rollout_max_new_tokens,
                    stop_strings=stop_strings,
                )
            parsed = parse_generation(generation.text)
            rollout_text = parsed.rendered_text or generation.text.strip()
            rollouts.append(rollout_text)
            rollout_kinds.append(parsed.kind)
            total_tokens_generated += generation.generated_tokens

        divergence = divergence_from_rollouts(rollouts, self.ngram_size)
        value = max(0.0, min(1.0, 1.0 - (self.alpha * divergence)))

        return value, {
            "rollouts": rollouts,
            "divergence": divergence,
            "average_similarity": 1.0 - divergence,
            "tokens_generated": total_tokens_generated,
            "rollout_kinds": rollout_kinds,
        }

    def __call__(self, new_text: str, parent_cache: Any | None = None) -> tuple[float, dict[str, Any]]:
        return self.score_trajectory(new_text, parent_cache=parent_cache)


def run_divergence_sanity_check() -> None:
    aligned = [
        "Add the two quantities to get 12.",
        "Add both values to obtain 12.",
        "Now sum the numbers, giving 12.",
    ]
    conflicting = [
        "Subtract 5 from 17 to get 12.",
        "Multiply the two values and get 85.",
        "The total should actually be 9 after dividing.",
    ]

    aligned_divergence = divergence_from_rollouts(aligned)
    conflicting_divergence = divergence_from_rollouts(conflicting)

    print(f"aligned_divergence={aligned_divergence:.4f}")
    print(f"conflicting_divergence={conflicting_divergence:.4f}")

    if conflicting_divergence <= aligned_divergence:
        raise SystemExit("Divergence sanity check failed: conflicting rollouts should diverge more than aligned rollouts.")

    print("Divergence sanity check passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the lookahead entropy scorer.")
    parser.add_argument("--run-live-rollouts", action="store_true")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--trajectory",
        default=(
            "You are solving a GSM8K math word problem.\n"
            "Problem: If a box has 3 red balls and 4 blue balls, how many balls are there in total?\n"
            "Reasoning so far:\n"
            "Step 1: We need to add the red and blue balls together.\n\n"
            "Next step:"
        ),
    )
    args = parser.parse_args()

    run_divergence_sanity_check()

    if not args.run_live_rollouts:
        return

    from model_utils import load_model

    bundle = load_model(args.model_name)
    scorer = LookaheadEntropyScorer(bundle=bundle)
    value, details = scorer.score_trajectory(args.trajectory)
    print(f"value={value:.4f}")
    print(f"divergence={details['divergence']:.4f}")
    for index, rollout in enumerate(details["rollouts"], start=1):
        print(f"rollout_{index}={rollout}")


if __name__ == "__main__":
    main()
