from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import math
import time
from typing import TYPE_CHECKING, Any

from entropy_scorer import LookaheadEntropyScorer
from model_utils import clone_cache, create_empty_cache, generate_text_with_cache, prefill_prompt_cache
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

if TYPE_CHECKING:
    from model_utils import ModelBundle


@dataclass
class MCTSConfig:
    branch_factor: int = 3
    max_steps: int = 8
    num_simulations: int = 24
    generation_temperature: float = 0.3
    generation_max_new_tokens: int = 64
    exploration_constant: float = 1.4
    stop_strings: list[str] = field(default_factory=lambda: ["</step>", "</final>"])


@dataclass
class MCTSNode:
    steps: list[str]
    prior_value: float
    parent: "MCTSNode | None" = None
    visits: int = 0
    value_sum: float = 0.0
    finished: bool = False
    cache: Any | None = None
    children: list["MCTSNode"] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    is_expanded: bool = False

    @property
    def mean_value(self) -> float:
        if self.visits == 0:
            return self.prior_value
        return self.value_sum / self.visits

    @property
    def depth(self) -> int:
        return len(self.steps)


class MCTSSolver:
    def __init__(self, bundle: "ModelBundle", scorer: LookaheadEntropyScorer, config: MCTSConfig | None = None) -> None:
        self.bundle = bundle
        self.scorer = scorer
        self.config = config or MCTSConfig()

    def solve(self, problem_id: int, problem: str) -> SearchResult:
        if self.bundle.backend == "mlx":
            return self._solve_with_cache(problem_id=problem_id, problem=problem)
        return self._solve_with_prompt_rebuild(problem_id=problem_id, problem=problem)

    def _solve_with_cache(self, problem_id: int, problem: str) -> SearchResult:
        started_at = time.perf_counter()
        root_cache = prefill_prompt_cache(
            self.bundle,
            build_cached_search_preamble(problem),
            cache=create_empty_cache(self.bundle.model),
        )
        root_value, root_scoring = self.scorer.score_trajectory(
            build_cached_next_block_prompt(),
            parent_cache=root_cache,
        )
        total_tokens_generated = root_scoring["tokens_generated"]

        root = MCTSNode(
            steps=[],
            prior_value=root_value,
            finished=False,
            cache=root_cache,
            metadata={"divergence": root_scoring["divergence"]},
        )
        best_node = root

        for _ in range(self.config.num_simulations):
            node = root
            path = [node]

            while node.is_expanded and node.children and not self._is_terminal(node):
                node = self._select_child(node)
                path.append(node)

            if not self._is_terminal(node):
                added_tokens = self._expand_node_with_cache(node=node)
                total_tokens_generated += added_tokens

                if node.children:
                    node = self._select_fresh_child(node)
                    path.append(node)

            reward = self._node_reward(node)
            self._backpropagate(path, reward)

            if self._result_ranking_key(node) > self._result_ranking_key(best_node):
                best_node = node

        candidate_nodes = [candidate for candidate in self._iterate_tree(root) if candidate is not root]
        if candidate_nodes:
            best_node = max(candidate_nodes, key=self._result_ranking_key)

        wall_clock_time = time.perf_counter() - started_at
        final_text = render_reasoning_trace(problem, best_node.steps)

        return SearchResult(
            algorithm="mcts",
            problem_id=problem_id,
            problem=problem,
            reasoning_steps=best_node.steps,
            final_text=final_text,
            final_answer=extract_prediction("\n".join(best_node.steps)),
            score=best_node.mean_value,
            total_tokens_generated=total_tokens_generated,
            wall_clock_time=wall_clock_time,
            metadata={
                "branch_factor": self.config.branch_factor,
                "num_simulations": self.config.num_simulations,
                "exploration_constant": self.config.exploration_constant,
                "visits": best_node.visits,
                **best_node.metadata,
            },
        )

    def _solve_with_prompt_rebuild(self, problem_id: int, problem: str) -> SearchResult:
        started_at = time.perf_counter()
        root_prompt = build_reasoning_prompt(problem, [])
        root_value, root_scoring = self.scorer.score_trajectory(root_prompt)
        total_tokens_generated = root_scoring["tokens_generated"]

        root = MCTSNode(
            steps=[],
            prior_value=root_value,
            finished=False,
            metadata={"divergence": root_scoring["divergence"]},
        )
        best_node = root

        for _ in range(self.config.num_simulations):
            node = root
            path = [node]

            while node.is_expanded and node.children and not self._is_terminal(node):
                node = self._select_child(node)
                path.append(node)

            if not self._is_terminal(node):
                added_tokens = self._expand_node(node=node, problem=problem)
                total_tokens_generated += added_tokens

                if node.children:
                    node = self._select_fresh_child(node)
                    path.append(node)

            reward = self._node_reward(node)
            self._backpropagate(path, reward)

            if self._result_ranking_key(node) > self._result_ranking_key(best_node):
                best_node = node

        candidate_nodes = [candidate for candidate in self._iterate_tree(root) if candidate is not root]
        if candidate_nodes:
            best_node = max(candidate_nodes, key=self._result_ranking_key)

        wall_clock_time = time.perf_counter() - started_at
        final_text = render_reasoning_trace(problem, best_node.steps)

        return SearchResult(
            algorithm="mcts",
            problem_id=problem_id,
            problem=problem,
            reasoning_steps=best_node.steps,
            final_text=final_text,
            final_answer=extract_prediction("\n".join(best_node.steps)),
            score=best_node.mean_value,
            total_tokens_generated=total_tokens_generated,
            wall_clock_time=wall_clock_time,
            metadata={
                "branch_factor": self.config.branch_factor,
                "num_simulations": self.config.num_simulations,
                "exploration_constant": self.config.exploration_constant,
                "visits": best_node.visits,
                **best_node.metadata,
            },
        )

    def _expand_node_with_cache(self, *, node: MCTSNode) -> int:
        if node.is_expanded:
            return 0

        if self._is_terminal(node):
            node.is_expanded = True
            return 0

        existing_signatures = {tuple(child.steps) for child in node.children}
        tokens_generated = 0

        for _ in range(self.config.branch_factor):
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
            tokens_generated += generation.generated_tokens
            if not next_step:
                continue
            if parsed.kind != "final" and is_redundant_step(node.steps, next_step):
                continue
            if parsed.kind == "final" and not node.steps:
                continue

            child_steps = node.steps + [next_step]
            signature = tuple(child_steps)
            if signature in existing_signatures:
                continue
            existing_signatures.add(signature)

            value, scoring_details = self.scorer.score_trajectory(
                build_cached_next_block_prompt(),
                parent_cache=child_cache,
            )
            tokens_generated += scoring_details["tokens_generated"]

            child = MCTSNode(
                steps=child_steps,
                prior_value=value,
                parent=node,
                finished=parsed.kind == "final" or looks_complete(next_step),
                cache=child_cache,
                metadata={
                    "divergence": scoring_details["divergence"],
                    "rollouts": scoring_details["rollouts"],
                    "generated_kind": parsed.kind,
                    "generated_final_answer": parsed.final_answer,
                },
            )
            node.children.append(child)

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
            tokens_generated += final_generation.generated_tokens
            if parsed_final.kind == "final" and parsed_final.rendered_text:
                child_steps = node.steps + [parsed_final.rendered_text]
                signature = tuple(child_steps)
                if signature not in existing_signatures:
                    existing_signatures.add(signature)
                    value, scoring_details = self.scorer.score_trajectory(
                        build_cached_next_block_prompt(),
                        parent_cache=final_cache,
                    )
                    tokens_generated += scoring_details["tokens_generated"]
                    child = MCTSNode(
                        steps=child_steps,
                        prior_value=value,
                        parent=node,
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
                    node.children.append(child)

        node.is_expanded = True
        return tokens_generated

    def _expand_node(self, *, node: MCTSNode, problem: str) -> int:
        from model_utils import generate_text

        if node.is_expanded:
            return 0

        if self._is_terminal(node):
            node.is_expanded = True
            return 0

        prompt = build_reasoning_prompt(problem, node.steps)
        existing_signatures = {tuple(child.steps) for child in node.children}
        tokens_generated = 0

        for _ in range(self.config.branch_factor):
            generation = generate_text(
                self.bundle,
                prompt,
                temperature=self.config.generation_temperature,
                max_new_tokens=self.config.generation_max_new_tokens,
                stop_strings=self.config.stop_strings,
            )
            parsed = parse_generation(generation.text)
            next_step = parsed.rendered_text
            tokens_generated += generation.generated_tokens
            if not next_step:
                continue
            if parsed.kind != "final" and is_redundant_step(node.steps, next_step):
                continue
            if parsed.kind == "final" and not node.steps:
                continue

            child_steps = node.steps + [next_step]
            signature = tuple(child_steps)
            if signature in existing_signatures:
                continue
            existing_signatures.add(signature)

            trajectory_prompt = build_reasoning_prompt(problem, child_steps)
            value, scoring_details = self.scorer.score_trajectory(trajectory_prompt)
            tokens_generated += scoring_details["tokens_generated"]

            child = MCTSNode(
                steps=child_steps,
                prior_value=value,
                parent=node,
                finished=parsed.kind == "final" or looks_complete(next_step),
                metadata={
                    "divergence": scoring_details["divergence"],
                    "rollouts": scoring_details["rollouts"],
                    "generated_kind": parsed.kind,
                    "generated_final_answer": parsed.final_answer,
                },
            )
            node.children.append(child)

        if node.steps:
            final_generation = generate_text(
                self.bundle,
                build_final_answer_prompt(problem, node.steps),
                temperature=0.0,
                max_new_tokens=self.config.generation_max_new_tokens,
                stop_strings=self.config.stop_strings,
            )
            parsed_final = parse_generation(final_generation.text)
            tokens_generated += final_generation.generated_tokens
            if parsed_final.kind == "final" and parsed_final.rendered_text:
                child_steps = node.steps + [parsed_final.rendered_text]
                signature = tuple(child_steps)
                if signature not in existing_signatures:
                    existing_signatures.add(signature)
                    trajectory_prompt = build_reasoning_prompt(problem, child_steps)
                    value, scoring_details = self.scorer.score_trajectory(trajectory_prompt)
                    tokens_generated += scoring_details["tokens_generated"]
                    child = MCTSNode(
                        steps=child_steps,
                        prior_value=value,
                        parent=node,
                        finished=True,
                        metadata={
                            "divergence": scoring_details["divergence"],
                            "rollouts": scoring_details["rollouts"],
                            "generated_kind": parsed_final.kind,
                            "generated_final_answer": parsed_final.final_answer,
                            "candidate_type": "final_proposal",
                        },
                    )
                    node.children.append(child)

        node.is_expanded = True
        return tokens_generated

    def _select_child(self, node: MCTSNode) -> MCTSNode:
        unvisited_children = [child for child in node.children if child.visits == 0]
        if unvisited_children:
            return max(unvisited_children, key=self._fresh_child_key)

        log_parent_visits = math.log(max(1, node.visits))
        return max(
            node.children,
            key=lambda child: (
                child.mean_value
                + self.config.exploration_constant * math.sqrt(log_parent_visits / child.visits)
            ),
        )

    def _select_fresh_child(self, node: MCTSNode) -> MCTSNode:
        return max(node.children, key=self._fresh_child_key)

    @staticmethod
    def _fresh_child_key(node: MCTSNode) -> tuple[int, float, float]:
        return (1 if node.finished else 0, node.prior_value, -node.depth)

    def _node_reward(self, node: MCTSNode) -> float:
        return node.prior_value

    def _is_terminal(self, node: MCTSNode) -> bool:
        return node.finished or node.depth >= self.config.max_steps

    @staticmethod
    def _backpropagate(path: list[MCTSNode], reward: float) -> None:
        for node in path:
            node.visits += 1
            node.value_sum += reward

    def _result_ranking_key(self, node: MCTSNode) -> tuple[int, float, float, int]:
        return (1 if node.finished else 0, node.mean_value, node.prior_value, node.visits)

    @staticmethod
    def _iterate_tree(root: MCTSNode) -> list[MCTSNode]:
        stack = [root]
        nodes: list[MCTSNode] = []
        while stack:
            node = stack.pop()
            nodes.append(node)
            stack.extend(reversed(node.children))
        return nodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MCTS search on a single problem.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--problem",
        default="If Alice has 5 apples and buys 7 more, how many apples does she have now?",
    )
    parser.add_argument("--problem-id", type=int, default=0)
    parser.add_argument("--num-simulations", type=int, default=24)
    parser.add_argument("--exploration-constant", type=float, default=1.4)
    args = parser.parse_args()

    from model_utils import load_model

    bundle = load_model(args.model_name)
    scorer = LookaheadEntropyScorer(bundle=bundle)
    solver = MCTSSolver(
        bundle=bundle,
        scorer=scorer,
        config=MCTSConfig(
            num_simulations=args.num_simulations,
            exploration_constant=args.exploration_constant,
        ),
    )
    result = solver.solve(problem_id=args.problem_id, problem=args.problem)

    print(result.final_text)
    print(f"predicted_answer={result.final_answer}")
    print(f"score={result.score:.4f}")
    print(f"tokens_generated={result.total_tokens_generated}")
    print(f"wall_clock_time={result.wall_clock_time:.2f}s")


if __name__ == "__main__":
    main()
