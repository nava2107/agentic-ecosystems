"""figures and tables for the report, made only from saved result files (nothing is simulated)

python src/analysis/make_figures.py

reads:
    results/evolution/   the newest finished llm evolution file and the newest deterministic one
    results/runs/        the star runs on the unseen test seeds (if they exist)
writes everything to results/figures/ (pdf for latex, png to look at)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "core"))
from simulation import build_neighbors, expected_forwarding_accuracy  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "figures"

# colours: one per evolution run, grey for the baselines
RUN_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]
BASELINE = "#52514e"
LIGHT = "#c3c2b7"
INK = "#0b0b0b"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": LIGHT,
    "axes.labelcolor": INK,
    "xtick.color": BASELINE,
    "ytick.color": BASELINE,
    "axes.grid": True,
    "grid.color": "#e8e7e3",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "axes.axisbelow": True,
})


def newest_evolution(deterministic):
    files = []
    for path in (RESULTS / "evolution").glob("evolution_*.json"):
        data = json.loads(path.read_text())
        if data.get("finished") and data["settings"]["deterministic"] == deterministic:
            files.append((path.stat().st_mtime, path, data))
    if not files:
        return None, None
    _, path, data = max(files, key=lambda item: item[0])
    return path, data


def star_test_scores(test_seeds):
    """newest llm star run for every test seed, None if some seed is missing"""
    newest = {}
    for path in (RESULTS / "runs").glob("run_star_seed*.json"):
        run = json.loads(path.read_text())
        if run.get("run_type") != "llm" or run["task_seed"] not in test_seeds:
            continue
        seed = run["task_seed"]
        if seed not in newest or run["saved_at_utc"] > newest[seed]["saved_at_utc"]:
            newest[seed] = run
    if set(newest) != set(test_seeds):
        return None
    return [newest[seed]["accuracy"] for seed in test_seeds], newest[test_seeds[0]]["connections"]


def ideal(network):
    return expected_forwarding_accuracy(build_neighbors(network))[-1]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"saved {name}")


def fitness_per_generation(llm, deterministic):
    panels = 2 if deterministic else 1
    fig, axes = plt.subplots(1, panels, figsize=(5.2 * panels, 3.4), sharey=True, squeeze=False)

    ax = axes[0][0]
    ring = llm["searches"][0]["ring_fitness"]
    for i, search in enumerate(llm["searches"]):
        generations = [g["generation"] for g in search["history"]]
        colour = RUN_COLOURS[i % len(RUN_COLOURS)]
        ax.plot(generations, [g["best_fitness"] for g in search["history"]],
                color=colour, linewidth=2, marker="o", markersize=4,
                label=f"run {i + 1} best")
        ax.plot(generations, [g["mean_fitness"] for g in search["history"]],
                color=colour, linewidth=1.2, linestyle=":", label=f"run {i + 1} mean")
    ax.axhline(ring, color=BASELINE, linewidth=1.2, linestyle="--")
    middle = search["history"][-1]["generation"] / 2
    ax.text(middle, ring + 0.003, f"ring ({ring:.3f})", color=BASELINE, va="bottom",
            ha="center", fontsize=9)
    ax.set_title("LLM agents (training seeds)", fontsize=10, loc="left")
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness (mean accuracy)")
    ax.legend(fontsize=8, ncol=2, loc="lower right")

    if deterministic:
        ax = axes[0][1]
        histories = [[g["best_fitness"] for g in s["history"]] for s in deterministic["searches"]]
        generations = range(len(histories[0]))
        for history in histories:
            ax.plot(generations, history, color=LIGHT, linewidth=0.8, alpha=0.6,
                    drawstyle="steps-post")
        ax.plot(generations, [mean(values) for values in zip(*histories)],
                color=RUN_COLOURS[0], linewidth=2, label=f"mean best of {len(histories)} runs")
        ax.axhline(0.875, color=BASELINE, linewidth=1.2, linestyle="--")
        ax.text(len(histories[0]) - 1, 0.875 - 0.004, "ring (0.875)", color=BASELINE,
                va="top", ha="right", fontsize=9)
        ax.set_title("perfect forwarding, no LLM", fontsize=10, loc="left")
        ax.set_xlabel("generation")
        ax.legend(fontsize=8, loc="lower right")
    axes[0][0].set_ylim(0.8, 1.01)
    save(fig, "fitness_per_generation")


def draw_networks(networks, titles, name):
    # a force layout per network shows the shape (hubs, cycles, leaves) better than a circle.
    # the agent(s) with the most neighbours are coloured when they have 4 or more
    fig, axes = plt.subplots(1, len(networks), figsize=(2.6 * len(networks), 2.9))
    for ax, network, title in zip(axes, networks, titles):
        graph = nx.Graph(network)
        positions = nx.spring_layout(graph, seed=1, iterations=500)  # fixed seed, same picture every time
        top = max(dict(graph.degree()).values())
        colours = [RUN_COLOURS[0] if graph.degree(n) == top and top >= 4 else LIGHT
                   for n in sorted(graph.nodes())]
        nx.draw_networkx_edges(graph, positions, ax=ax, edge_color=BASELINE, width=1.5)
        nx.draw_networkx_nodes(graph, positions, nodelist=sorted(graph.nodes()), ax=ax,
                               node_color=colours, node_size=330,
                               edgecolors="white", linewidths=2)
        nx.draw_networkx_labels(graph, positions, ax=ax, font_size=8, font_color=INK)
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
        ax.set_aspect("equal")
    save(fig, name)


def test_accuracy(llm, star):
    test = llm["test"]
    groups = [("ring", test["ring"]["test_accuracy_per_seed"], BASELINE)]
    if star is not None:
        groups.append(("star+1 edge", star[0], BASELINE))
    for i, entry in enumerate(test["evolved"]):
        groups.append((f"evolved\nrun {i + 1}", entry["test_accuracy_per_seed"],
                       RUN_COLOURS[i % len(RUN_COLOURS)]))

    fig, ax = plt.subplots(figsize=(1.3 * len(groups) + 1.5, 3.4))
    for x, (label, scores, colour) in enumerate(groups):
        # small sideways spread so equal scores don't hide each other
        spread = [x + (j - (len(scores) - 1) / 2) * 0.03 for j in range(len(scores))]
        ax.scatter(spread, scores, color=colour, s=22, alpha=0.75,
                   edgecolors="white", linewidths=0.6, zorder=3)
        ax.plot([x - 0.25, x + 0.25], [mean(scores)] * 2, color=INK, linewidth=2, zorder=4)
        ax.text(x + 0.3, mean(scores), f"{mean(scores):.3f}", va="center", fontsize=8,
                color=INK)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.6, len(groups) - 0.2)
    ax.set_ylabel("accuracy after 3 rounds")
    ax.set_title(f"unseen test seeds ({len(test['test_seeds'])} task cases, "
                 "dots = seeds, line = mean)", fontsize=10, loc="left")
    save(fig, "test_accuracy")


def llm_loss_by_degree(llm):
    """llm accuracy compared with perfect forwarding, grouped by the largest hub"""
    losses = defaultdict(list)
    for entry in llm["simulations"]:
        network = json.loads(entry["connections"])
        top = max(len(found) for found in build_neighbors(network).values())
        losses[top].append(ideal(network) - entry["accuracy"])
    degrees = sorted(losses)

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    # groups with under 10 simulations are drawn pale, they are too small to trust
    colours = [RUN_COLOURS[0] if len(losses[d]) >= 10 else LIGHT for d in degrees]
    ax.bar(degrees, [mean(losses[d]) for d in degrees], width=0.6, color=colours,
           edgecolor="white", linewidth=2)
    for d in degrees:
        note = " (few)" if len(losses[d]) < 10 else ""
        ax.text(d, mean(losses[d]), f"n={len(losses[d])}{note}", ha="center", va="bottom",
                fontsize=8, color=BASELINE)
    ax.set_xticks(degrees)
    ax.set_xlabel("most neighbours of any agent")
    ax.set_ylabel("mean accuracy lost vs perfect")
    ax.grid(axis="x", visible=False)
    save(fig, "llm_loss_by_degree")
    return {d: (len(losses[d]), mean(losses[d])) for d in degrees}


def write_tables(llm, deterministic, star, loss):
    test = llm["test"]
    lines = ["# results tables", "", "## unseen test seeds", "",
             "| network | test mean | better/equal/worse than ring | diameter | "
             "avg shortest path | max degree |",
             "|---|---|---|---|---|---|"]
    ring = test["ring"]
    m = ring["measures"]
    lines.append(f"| ring | {ring['test_mean']:.3f} | | {m['diameter']} | "
                 f"{m['average_shortest_path']} | {m['max_degree']} |")
    if star is not None:
        star_graph = nx.Graph(star[1])
        diffs = [a - b for a, b in zip(star[0], ring["test_accuracy_per_seed"])]
        lines.append(
            f"| star+1 edge | {mean(star[0]):.3f} | "
            f"{sum(d > 0 for d in diffs)}/{sum(d == 0 for d in diffs)}/"
            f"{sum(d < 0 for d in diffs)} | {nx.diameter(star_graph)} | "
            f"{nx.average_shortest_path_length(star_graph):.3f} | "
            f"{max(dict(star_graph.degree()).values())} |")
    for i, entry in enumerate(test["evolved"]):
        m = entry["measures"]
        b, e, w = entry["seeds_better_equal_worse"]
        lines.append(f"| evolved run {i + 1} | {entry['test_mean']:.3f} | {b}/{e}/{w} | "
                     f"{m['diameter']} | {m['average_shortest_path']} | {m['max_degree']} |")
    s = llm["summary"]
    lines += ["", f"mean difference to ring: {s['mean_difference_to_ring']:+.3f} "
                  f"(sd {s['std_difference_to_ring']:.3f} over {len(test['evolved'])} runs)",
              "", "## llm accuracy lost vs perfect forwarding", "",
              "| most neighbours | simulations | mean loss |", "|---|---|---|"]
    lines += [f"| {d} | {n} | {value:.4f} |" for d, (n, value) in loss.items()]
    if deterministic:
        finals = [search["best_fitness"] for search in deterministic["searches"]]
        degrees = [entry["measures"]["max_degree"] for entry in deterministic["test"]["evolved"]]
        lines += ["", f"## deterministic runs ({len(finals)})", "",
                  f"best fitness: mean {mean(finals):.3f}, min {min(finals):.3f}, "
                  f"runs reaching 1.0: {sum(f == 1.0 for f in finals)}",
                  "max degree of the best networks: "
                  + ", ".join(f"{d}: {degrees.count(d)}" for d in sorted(set(degrees)))]
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")
    print("saved tables.md")


def main():
    llm_path, llm = newest_evolution(deterministic=False)
    if llm is None:
        sys.exit("no finished llm evolution file in results/evolution")
    det_path, deterministic = newest_evolution(deterministic=True)
    print(f"llm evolution: {llm_path.name}")
    print(f"deterministic: {det_path.name if det_path else 'not found, skipping that panel'}")
    star = star_test_scores(llm["test"]["test_seeds"])
    print("star test: " + ("found" if star else "not complete, skipping star"))

    fitness_per_generation(llm, deterministic)
    evolved = [entry["connections"] for entry in llm["test"]["evolved"]]
    ring = [[i, (i + 1) % 8] for i in range(8)]
    networks, titles = [ring], ["ring (baseline)"]
    if star is not None:
        networks.append(star[1])
        titles.append("star + 1 edge")
    networks += evolved
    titles += [f"evolved run {i + 1}" for i in range(len(evolved))]
    draw_networks(networks, titles, "networks")
    test_accuracy(llm, star)
    loss = llm_loss_by_degree(llm)
    write_tables(llm, deterministic, star, loss)


if __name__ == "__main__":
    main()
