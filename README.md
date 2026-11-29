# agentic-ecosystems
This project investigates whether evolving communication links between eight LLM agents (run locally with [Ollama](https://ollama.com)) improves information sharing compared with a fixed ring network. Each agent starts with one word of an eight-word message and exchanges information with its neighbours over three rounds. A genetic algorithm evolves the network while keeping the communication budget fixed at eight undirected links. We also use a deterministic Python client to compare the LLM results with perfect information sharing.

## Setup
Requires Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For LLM runs, install Ollama and pull the model set in `src/core/simulation.py`
(currently `llama3.1:8b`):

```bash
ollama pull llama3.1:8b
python pilot/scripts/check_model.py   # quick check that Ollama answers
```

The `--deterministic` option runs without Ollama.

## Usage

Single simulation:

```bash
python src/core/ring_baseline.py --seed 1
python src/core/ring_baseline.py --network networks/star.json
python src/core/ring_baseline.py --deterministic
```

Evolution:

```bash
python src/core/evolution.py --deterministic --runs 30
python src/core/evolution.py --population 6 --generations 5 --runs 3
python src/core/evolution.py --resume results/evolution/<file>.json
```

Figures and tests:

```bash
python src/analysis/make_figures.py
python -m pytest tests -q
```

## Layout
```
agentic-ecosystems/
├── README.md
├── requirements.txt
├── SOURCES.md # methods and references behind the code
├── .gitignore
├── networks/
│   ├── ring.json # baseline ring (8 links)
│   └── star.json # star + 1 extra link (hand-designed comparison)
├── src/
│   ├── core/
│   │   ├── simulation.py # 8 LLM agents, 3 rounds, accuracy
│   │   ├── evolution.py # genetic algorithm over networks
│   │   ├── deterministic_client.py # perfect forwarding (no LLM)
│   │   └── ring_baseline.py # run one simulation from the terminal
│   └── analysis/
│       └── make_figures.py # figures and tables from saved results
├── tests/
│   ├── test_simulation.py
│   └── test_evolution.py
├── results/
│   ├── evolution/ # final evolution runs (LLM + deterministic)
│   ├── runs/ # one .json file per simulation
│   └── figures/ # report figures + tables.md
└── pilot/ # early tests (report Section 4.1)
    ├── README.md
    ├── pilot_results.md
    ├── scripts/
    │   ├── ring_baseline.py
    │   ├── ring_baseline_old.py
    │   ├── two_agents.py
    │   ├── three_agents.py
    │   └── check_model.py
    └── logs/ # logs of the pilot ring runs and early test runs
```

## Results

Full results are available in [`results/figures/tables.md`](results/figures/tables.md)

On ten unseen test cases, the ring achieved a mean accuracy of 0.873, while the three evolved networks achieved 0.991, 0.963 and 0.989. The improvement came mainly from shorter communication paths rather than differences in the agents' merging ability.

## Sources

The methods and papers the code builds on are listed in [`SOURCES.md`](SOURCES.md).
