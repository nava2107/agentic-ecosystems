"""terminal entry point; the reusable implementation is in simulation.py."""
import argparse
import json

from simulation import run_simulation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--network", help="JSON file containing eight undirected connections.")
    args = parser.parse_args()

    connections = None
    if args.network:
        with open(args.network, encoding="utf-8") as handle:
            connections = json.load(handle)
    print(f"Network: {args.network or 'default ring'}")
    result = run_simulation(connections, task_seed=args.seed)
    print(f"Returned accuracy: {result['accuracy']:.4f}")


if __name__ == "__main__":
    main()
