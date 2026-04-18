from __future__ import annotations

from dataclasses import dataclass
import argparse
import time

from model_utils import ModelBundle, generate_text, load_model
from search_utils import SearchResult, extract_prediction


DEFAULT_SYSTEM_PROMPT = (
    "You are solving a GSM8K math word problem. "
    "Reason carefully and end with `Final answer: <number>`."
)


@dataclass
class DirectConfig:
    temperature: float = 0.0
    max_new_tokens: int = 256
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


class DirectSolver:
    def __init__(self, bundle: ModelBundle, config: DirectConfig | None = None) -> None:
        self.bundle = bundle
        self.config = config or DirectConfig()

    def solve(self, problem_id: int, problem: str) -> SearchResult:
        started_at = time.perf_counter()
        generation = generate_text(
            self.bundle,
            problem,
            temperature=self.config.temperature,
            max_new_tokens=self.config.max_new_tokens,
            stop_strings=[],
            system_prompt=self.config.system_prompt,
        )
        wall_clock_time = time.perf_counter() - started_at
        return SearchResult(
            algorithm="vanilla",
            problem_id=problem_id,
            problem=problem,
            reasoning_steps=[],
            final_text=generation.raw_text.strip(),
            final_answer=extract_prediction(generation.raw_text),
            score=0.0,
            total_tokens_generated=generation.generated_tokens,
            wall_clock_time=wall_clock_time,
            metadata={"backend": "direct", "system_prompt": self.config.system_prompt},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a direct no-search baseline on a single problem.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--problem",
        default="If Alice has 5 apples and buys 7 more, how many apples does she have now?",
    )
    parser.add_argument("--problem-id", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    bundle = load_model(args.model_name)
    solver = DirectSolver(
        bundle=bundle,
        config=DirectConfig(
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        ),
    )
    result = solver.solve(problem_id=args.problem_id, problem=args.problem)
    print(result.final_text)
    print(f"predicted_answer={result.final_answer}")
    print(f"tokens_generated={result.total_tokens_generated}")
    print(f"wall_clock_time={result.wall_clock_time:.2f}s")


if __name__ == "__main__":
    main()
