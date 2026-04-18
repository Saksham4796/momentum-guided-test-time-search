from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import time
from typing import Any

from entropy_scorer import LookaheadEntropyScorer
from model_utils import (
    DEFAULT_STOP_STRINGS,
    ModelBundle,
    clone_cache,
    create_empty_cache,
    generate_text,
    generate_text_with_cache,
    load_model,
    prefill_prompt_cache,
)
from search_utils import (
    SearchResult,
    build_cached_final_block_prompt,
    build_cached_next_block_prompt,
    build_cached_search_preamble,
    build_final_answer_prompt,
    build_reasoning_prompt,
    extract_prediction,
    is_redundant_step,
    looks_complete,
    parse_generation,
    render_reasoning_trace,
)


@dataclass
class ToTConfig:
    branch_factor: int = 3
    beam_size: int = 3
    max_steps: int = 8
    generation_temperature: float = 0.3
    generation_max_new_tokens: int = 64
    stop_strings: list[str] = field(default_factory=lambda: list(DEFAULT_STOP_STRINGS))


@dataclass
class ToTNode:
    steps: list[str]
    score: float
    total_tokens_generated: int
    finished: bool = False
    cache: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class TreeOfThoughtsSolver:
    def __init__(self, bundle: ModelBundle, scorer: LookaheadEntropyScorer, config: ToTConfig | None = None) -> None:
        self.bundle = bundle
        self.scorer = scorer
        self.config = config or ToTConfig()

    def solve(self, problem_id: int, problem: str) -> SearchResult:
        if self.bundle.backend == "mlx":
            return self._solve_with_cache(problem_id=problem_id, problem=problem)
        return self._solve_with_prompt_rebuild(problem_id=problem_id, problem=problem)

    def _solve_with_cache(self, problem_id: int, problem: str) -> SearchResult:
        root_cache = prefill_prompt_cache(
            self.bundle,
            build_cached_search_preamble(problem),
            cache=create_empty_cache(self.bundle.model),
        )
        frontier = [ToTNode(steps=[], score=0.0, total_tokens_generated=0, finished=False, cache=root_cache)]
        started_at = time.perf_counter()

        for _ in range(self.config.max_steps):
            candidates: list[ToTNode] = []
            seen_signatures: set[tuple[str, ...]] = set()

            for node in frontier:
                if node.finished:
                    self._add_candidate(candidates, seen_signatures, node)
                    continue

                for _branch in range(self.config.branch_factor):
                    child_cache = clone_cache(node.cache)
                    generation = generate_text_with_cache(
                        self.bundle,
                        build_cached_next_block_prompt(),
                        child_cache,
                        temperature=self.config.generation_temperature,
                        max_new_tokens=self.config.generation_max_new_tokens,
                        stop_strings=self.config.stop_strings,
                    )
                    parsed = parse_generation(generation.text)
                    next_step = parsed.rendered_text
                    if not next_step:
                        continue
                    if parsed.kind != "final" and is_redundant_step(node.steps, next_step):
                        continue
                    if parsed.kind == "final" and not node.steps:
                        continue

                    child_steps = node.steps + [next_step]
                    value, scoring_details = self.scorer.score_trajectory(
                        build_cached_next_block_prompt(),
                        parent_cache=child_cache,
                    )
                    child = ToTNode(
                        steps=child_steps,
                        score=value,
                        total_tokens_generated=(
                            node.total_tokens_generated
                            + generation.generated_tokens
                            + scoring_details["tokens_generated"]
                        ),
                        finished=parsed.kind == "final" or looks_complete(next_step),
                        cache=child_cache,
                        metadata={
                            "divergence": scoring_details["divergence"],
                            "rollouts": scoring_details["rollouts"],
                            "generated_kind": parsed.kind,
                            "generated_final_answer": parsed.final_answer,
                        },
                    )
                    self._add_candidate(candidates, seen_signatures, child)

                if node.steps:
                    final_cache = clone_cache(node.cache)
                    final_generation = generate_text_with_cache(
                        self.bundle,
                        build_cached_final_block_prompt(),
                        final_cache,
                        temperature=0.0,
                        max_new_tokens=self.config.generation_max_new_tokens,
                        stop_strings=self.config.stop_strings,
                    )
                    parsed_final = parse_generation(final_generation.text)
                    if parsed_final.kind == "final" and parsed_final.rendered_text:
                        child_steps = node.steps + [parsed_final.rendered_text]
                        value, scoring_details = self.scorer.score_trajectory(
                            build_cached_next_block_prompt(),
                            parent_cache=final_cache,
                        )
                        child = ToTNode(
                            steps=child_steps,
                            score=value,
                            total_tokens_generated=(
                                node.total_tokens_generated
                                + final_generation.generated_tokens
                                + scoring_details["tokens_generated"]
                            ),
                            finished=True,
                            cache=final_cache,
                            metadata={
                                "divergence": scoring_details["divergence"],
                                "rollouts": scoring_details["rollouts"],
                                "generated_kind": parsed_final.kind,
                                "generated_final_answer": parsed_final.final_answer,
                                "candidate_type": "final_proposal",
                            },
                        )
                        self._add_candidate(candidates, seen_signatures, child)

            if not candidates:
                break

            candidates.sort(key=self._ranking_key, reverse=True)
            frontier = candidates[: self.config.beam_size]

            if all(node.finished for node in frontier):
                break

        best_node = max(frontier, key=self._ranking_key) if frontier else ToTNode([], 0.0, 0)
        wall_clock_time = time.perf_counter() - started_at
        final_text = render_reasoning_trace(problem, best_node.steps)

        return SearchResult(
            algorithm="baseline_tot",
            problem_id=problem_id,
            problem=problem,
            reasoning_steps=best_node.steps,
            final_text=final_text,
            final_answer=extract_prediction("\n".join(best_node.steps)),
            score=best_node.score,
            total_tokens_generated=best_node.total_tokens_generated,
            wall_clock_time=wall_clock_time,
            metadata={
                "beam_size": self.config.beam_size,
                "branch_factor": self.config.branch_factor,
                **best_node.metadata,
            },
        )

    def _solve_with_prompt_rebuild(self, problem_id: int, problem: str) -> SearchResult:
        frontier = [ToTNode(steps=[], score=0.0, total_tokens_generated=0, finished=False)]
        started_at = time.perf_counter()

        for _ in range(self.config.max_steps):
            candidates: list[ToTNode] = []
            seen_signatures: set[tuple[str, ...]] = set()

            for node in frontier:
                if node.finished:
                    self._add_candidate(candidates, seen_signatures, node)
                    continue

                prompt = build_reasoning_prompt(problem, node.steps)
                for _branch in range(self.config.branch_factor):
                    generation = generate_text(
                        self.bundle,
                        prompt,
                        temperature=self.config.generation_temperature,
                        max_new_tokens=self.config.generation_max_new_tokens,
                        stop_strings=self.config.stop_strings,
                    )
                    parsed = parse_generation(generation.text)
                    next_step = parsed.rendered_text
                    if not next_step:
                        continue
                    if parsed.kind != "final" and is_redundant_step(node.steps, next_step):
                        continue
                    if parsed.kind == "final" and not node.steps:
                        continue

                    child_steps = node.steps + [next_step]
                    trajectory_prompt = build_reasoning_prompt(problem, child_steps)
                    value, scoring_details = self.scorer.score_trajectory(trajectory_prompt)
                    child = ToTNode(
                        steps=child_steps,
                        score=value,
                        total_tokens_generated=(
                            node.total_tokens_generated
                            + generation.generated_tokens
                            + scoring_details["tokens_generated"]
                        ),
                        finished=parsed.kind == "final" or looks_complete(next_step),
                        metadata={
                            "divergence": scoring_details["divergence"],
                            "rollouts": scoring_details["rollouts"],
                            "generated_kind": parsed.kind,
                            "generated_final_answer": parsed.final_answer,
                        },
                    )
                    self._add_candidate(candidates, seen_signatures, child)

                if node.steps:
                    final_generation = generate_text(
                        self.bundle,
                        build_final_answer_prompt(problem, node.steps),
                        temperature=0.0,
                        max_new_tokens=self.config.generation_max_new_tokens,
                        stop_strings=self.config.stop_strings,
                    )
                    parsed_final = parse_generation(final_generation.text)
                    if parsed_final.kind == "final" and parsed_final.rendered_text:
                        child_steps = node.steps + [parsed_final.rendered_text]
                        trajectory_prompt = build_reasoning_prompt(problem, child_steps)
                        value, scoring_details = self.scorer.score_trajectory(trajectory_prompt)
                        child = ToTNode(
                            steps=child_steps,
                            score=value,
                            total_tokens_generated=(
                                node.total_tokens_generated
                                + final_generation.generated_tokens
                                + scoring_details["tokens_generated"]
                            ),
                            finished=True,
                            metadata={
                                "divergence": scoring_details["divergence"],
                                "rollouts": scoring_details["rollouts"],
                                "generated_kind": parsed_final.kind,
                                "generated_final_answer": parsed_final.final_answer,
                                "candidate_type": "final_proposal",
                            },
                        )
                        self._add_candidate(candidates, seen_signatures, child)

            if not candidates:
                break

            candidates.sort(key=self._ranking_key, reverse=True)
            frontier = candidates[: self.config.beam_size]

            if all(node.finished for node in frontier):
                break

        best_node = max(frontier, key=self._ranking_key) if frontier else ToTNode([], 0.0, 0)
        wall_clock_time = time.perf_counter() - started_at
        final_text = render_reasoning_trace(problem, best_node.steps)

        return SearchResult(
            algorithm="baseline_tot",
            problem_id=problem_id,
            problem=problem,
            reasoning_steps=best_node.steps,
            final_text=final_text,
            final_answer=extract_prediction("\n".join(best_node.steps)),
            score=best_node.score,
            total_tokens_generated=best_node.total_tokens_generated,
            wall_clock_time=wall_clock_time,
            metadata={
                "beam_size": self.config.beam_size,
                "branch_factor": self.config.branch_factor,
                **best_node.metadata,
            },
        )

    @staticmethod
    def _add_candidate(candidates: list[ToTNode], seen_signatures: set[tuple[str, ...]], node: ToTNode) -> None:
        signature = tuple(node.steps)
        if signature in seen_signatures:
            return
        seen_signatures.add(signature)
        candidates.append(node)

    @staticmethod
    def _ranking_key(node: ToTNode) -> tuple[int, float, int]:
        return (1 if node.finished else 0, node.score, -len(node.steps))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Tree-of-Thoughts baseline on a single problem.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--problem",
        default="If Alice has 5 apples and buys 7 more, how many apples does she have now?",
    )
    parser.add_argument("--problem-id", type=int, default=0)
    args = parser.parse_args()

    bundle = load_model(args.model_name)
    scorer = LookaheadEntropyScorer(bundle=bundle)
    solver = TreeOfThoughtsSolver(bundle=bundle, scorer=scorer)
    result = solver.solve(problem_id=args.problem_id, problem=args.problem)

    print(result.final_text)
    print(f"predicted_answer={result.final_answer}")
    print(f"score={result.score:.4f}")
    print(f"tokens_generated={result.total_tokens_generated}")
    print(f"wall_clock_time={result.wall_clock_time:.2f}s")


if __name__ == "__main__":
    main()
