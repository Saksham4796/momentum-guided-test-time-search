from __future__ import annotations

import argparse
import csv
from datetime import datetime
import gc
from pathlib import Path
import statistics
import threading
import time
from typing import TYPE_CHECKING, Any

from search_utils import answers_match, extract_gsm8k_answer

if TYPE_CHECKING:
    from baseline_tot import TreeOfThoughtsSolver
    from direct_solver import DirectSolver
    from mcts_search import MCTSSolver
    from momentum_search import MomentumGuidedSolver
    from search_utils import SearchResult


CSV_COLUMNS = [
    "Problem ID",
    "Algorithm",
    "Correctness (1/0)",
    "Wall-Clock Time (seconds)",
    "Total Tokens Generated",
    "Peak Memory Usage (MB)",
    "Predicted Answer",
    "Ground Truth",
    "Score",
    "Error",
]


class PeakMemoryTracker:
    def __init__(self, poll_interval: float = 0.05) -> None:
        self.poll_interval = poll_interval
        import psutil

        self.process = psutil.Process()
        self.peak_bytes = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "PeakMemoryTracker":
        self.peak_bytes = self.process.memory_info().rss
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)

    def _poll(self) -> None:
        while not self._stop_event.is_set():
            self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
            time.sleep(self.poll_interval)

    @property
    def peak_megabytes(self) -> float:
        return self.peak_bytes / (1024 ** 2)


def maybe_clear_runtime_cache() -> None:
    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def select_dataset_subset(split: str, subset_size: int, shuffle: bool, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset("gsm8k", "main", split=split)
    if shuffle:
        dataset = dataset.shuffle(seed=seed)
    subset_size = min(subset_size, len(dataset))
    return [dataset[index] for index in range(subset_size)]


def format_summary(rows: list[dict[str, Any]]) -> str:
    algorithms = list(dict.fromkeys(row["Algorithm"] for row in rows))
    header = (
        f"{'Algorithm':<18}"
        f"{'Accuracy':>12}"
        f"{'Avg Time(s)':>14}"
        f"{'Avg Tokens':>14}"
        f"{'Avg Peak MB':>14}"
    )
    lines = [header, "-" * len(header)]

    for algorithm in algorithms:
        subset = [row for row in rows if row["Algorithm"] == algorithm and not row["Error"]]
        if not subset:
            lines.append(f"{algorithm:<18}{'n/a':>12}{'n/a':>14}{'n/a':>14}{'n/a':>14}")
            continue

        accuracy = statistics.mean(row["Correctness (1/0)"] for row in subset)
        avg_time = statistics.mean(row["Wall-Clock Time (seconds)"] for row in subset)
        avg_tokens = statistics.mean(row["Total Tokens Generated"] for row in subset)
        avg_peak_memory = statistics.mean(row["Peak Memory Usage (MB)"] for row in subset)
        lines.append(
            f"{algorithm:<18}"
            f"{accuracy:>12.3f}"
            f"{avg_time:>14.2f}"
            f"{avg_tokens:>14.1f}"
            f"{avg_peak_memory:>14.1f}"
        )

    return "\n".join(lines)


def build_timestamped_output_path(path_value: str) -> Path:
    base_path = Path(path_value)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = base_path.suffix or ".csv"
    stem = base_path.stem if base_path.suffix else base_path.name
    return base_path.with_name(f"{stem}_{timestamp}{suffix}")


def run_solver(
    solver: "DirectSolver | TreeOfThoughtsSolver | MomentumGuidedSolver | MCTSSolver",
    *,
    problem_id: int,
    problem: str,
) -> tuple["SearchResult | None", float, str | None]:
    with PeakMemoryTracker() as tracker:
        started_at = time.perf_counter()
        try:
            result = solver.solve(problem_id=problem_id, problem=problem)
            error = None
        except Exception as exc:  # pragma: no cover - runtime-dependent failure path
            result = None
            error = str(exc)
        elapsed = time.perf_counter() - started_at

    if result is not None and result.wall_clock_time <= 0:
        result.wall_clock_time = elapsed
    return result, tracker.peak_megabytes, error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate vanilla decoding, ToT, momentum-guided search, and MCTS on GSM8K.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--backend", choices=["auto", "transformers", "mlx"], default="auto")
    parser.add_argument("--split", default="test")
    parser.add_argument("--subset-size", type=int, default=50)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-csv", default="results/gsm8k_comparison.csv")
    parser.add_argument("--branch-factor", type=int, default=3)
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--generation-temperature", type=float, default=0.3)
    parser.add_argument("--generation-max-new-tokens", type=int, default=64)
    parser.add_argument("--vanilla-temperature", type=float, default=0.0)
    parser.add_argument("--vanilla-max-new-tokens", type=int, default=256)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--rollout-count", type=int, default=3)
    parser.add_argument("--rollout-temperature", type=float, default=0.8)
    parser.add_argument("--rollout-max-new-tokens", type=int, default=64)
    parser.add_argument("--ngram-size", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--velocity-threshold", type=float, default=0.08)
    parser.add_argument("--exploration-branch-factor", type=int, default=None)
    parser.add_argument("--mcts-num-simulations", type=int, default=24)
    parser.add_argument("--mcts-exploration-constant", type=float, default=1.4)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from tqdm import tqdm

    from baseline_tot import ToTConfig, TreeOfThoughtsSolver
    from direct_solver import DirectConfig, DirectSolver
    from entropy_scorer import LookaheadEntropyScorer
    from mcts_search import MCTSConfig, MCTSSolver
    from model_utils import describe_runtime, load_model
    from momentum_search import MomentumConfig, MomentumGuidedSolver

    output_path = build_timestamped_output_path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing results to {output_path}")

    dataset = select_dataset_subset(
        split=args.split,
        subset_size=args.subset_size,
        shuffle=args.shuffle,
        seed=args.seed,
    )

    bundle = load_model(
        args.model_name,
        backend=args.backend,
        trust_remote_code=args.trust_remote_code,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
    )
    print(describe_runtime(bundle))

    scorer = LookaheadEntropyScorer(
        bundle=bundle,
        alpha=args.alpha,
        rollout_count=args.rollout_count,
        rollout_temperature=args.rollout_temperature,
        rollout_max_new_tokens=args.rollout_max_new_tokens,
        ngram_size=args.ngram_size,
    )
    direct_solver = DirectSolver(
        bundle=bundle,
        config=DirectConfig(
            temperature=args.vanilla_temperature,
            max_new_tokens=args.vanilla_max_new_tokens,
        ),
    )
    tot_solver = TreeOfThoughtsSolver(
        bundle=bundle,
        scorer=scorer,
        config=ToTConfig(
            branch_factor=args.branch_factor,
            beam_size=args.beam_size,
            max_steps=args.max_steps,
            generation_temperature=args.generation_temperature,
            generation_max_new_tokens=args.generation_max_new_tokens,
        ),
    )
    momentum_solver = MomentumGuidedSolver(
        bundle=bundle,
        scorer=scorer,
        config=MomentumConfig(
            branch_factor=args.branch_factor,
            beam_size=args.beam_size,
            max_steps=args.max_steps,
            generation_temperature=args.generation_temperature,
            generation_max_new_tokens=args.generation_max_new_tokens,
            gamma=args.gamma,
            eta=args.eta,
            velocity_threshold=args.velocity_threshold,
            exploration_branch_factor=args.exploration_branch_factor,
        ),
    )
    mcts_solver = MCTSSolver(
        bundle=bundle,
        scorer=scorer,
        config=MCTSConfig(
            branch_factor=args.branch_factor,
            max_steps=args.max_steps,
            num_simulations=args.mcts_num_simulations,
            generation_temperature=args.generation_temperature,
            generation_max_new_tokens=args.generation_max_new_tokens,
            exploration_constant=args.mcts_exploration_constant,
        ),
    )

    solvers = [
        ("vanilla", direct_solver),
        ("baseline_tot", tot_solver),
        ("momentum_search", momentum_solver),
        ("mcts", mcts_solver),
    ]

    rows: list[dict[str, Any]] = []
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for problem_id, example in enumerate(tqdm(dataset, desc="Evaluating GSM8K")):
            problem = example["question"]
            gold_answer = extract_gsm8k_answer(example["answer"])

            for algorithm_name, solver in solvers:
                result, peak_memory_mb, error = run_solver(
                    solver,
                    problem_id=problem_id,
                    problem=problem,
                )

                if result is None:
                    row = {
                        "Problem ID": problem_id,
                        "Algorithm": algorithm_name,
                        "Correctness (1/0)": 0,
                        "Wall-Clock Time (seconds)": 0.0,
                        "Total Tokens Generated": 0,
                        "Peak Memory Usage (MB)": round(peak_memory_mb, 2),
                        "Predicted Answer": None,
                        "Ground Truth": gold_answer,
                        "Score": 0.0,
                        "Error": error,
                    }
                else:
                    correct = int(answers_match(result.final_answer, gold_answer))
                    row = {
                        "Problem ID": problem_id,
                        "Algorithm": algorithm_name,
                        "Correctness (1/0)": correct,
                        "Wall-Clock Time (seconds)": round(result.wall_clock_time, 4),
                        "Total Tokens Generated": result.total_tokens_generated,
                        "Peak Memory Usage (MB)": round(peak_memory_mb, 2),
                        "Predicted Answer": result.final_answer,
                        "Ground Truth": gold_answer,
                        "Score": round(result.score, 4),
                        "Error": error,
                    }

                writer.writerow(row)
                csv_file.flush()
                rows.append(row)
                maybe_clear_runtime_cache()

    print()
    print(format_summary(rows))
    print()
    print(f"csv_written_to={output_path}")


if __name__ == "__main__":
    main()
