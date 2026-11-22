"""running one simulation from the terminal (the actual simulation is in simulation.py)

python src/core/ring_baseline.py --seed 1                                   # ring, Llama
python src/core/ring_baseline.py --seed 1 --network networks/star.json      # star, Llama
python src/core/ring_baseline.py --seed 1 --network networks/star.json --deterministic
"""
import argparse
import json
from pathlib import Path

from simulation import run_simulation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--network", help="JSON file containing eight undirected connections.")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use perfect Python forwarding instead of the LLM.")
    args = parser.parse_args()

    connections = None
    if args.network:
        with open(args.network, encoding="utf-8") as handle:
            connections = json.load(handle)
    network_name = Path(args.network).stem if args.network else "ring"

    client = None
    if args.deterministic:
        from deterministic_client import DeterministicClient
        client = DeterministicClient()
        network_name += "_deterministic"

    print(f"Network: {args.network or 'default ring'}")
    result = run_simulation(connections, task_seed=args.seed, client=client,
                            network_name=network_name)
    print(f"Accuracy by round: {[round(a, 4) for a in result['accuracy_by_round']]}")
    print(f"Ideal (perfect forwarding): {[round(a, 4) for a in result['ideal_accuracy_by_round']]}")
    print(f"Returned accuracy: {result['accuracy']:.4f}")


if __name__ == "__main__":
    main()
