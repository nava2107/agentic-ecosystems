"""simulation of 8 llm agents passing word records around a network

usage:
    from simulation import run_simulation
    result = run_simulation(connections, task_seed=1, verbose=False)
    score = result["accuracy"]   # between 0 and 1

connections is a list of eight pairs of agents (0-7), None gives the ring

errors are handled the same way for every network:
    bad network, seed or budget: ValueError before any model is called
    broken or too long model answer: counted as invalid, agent keeps its old record
    ollama/connection problems: the run stops and nothing is saved
"""
import json
import math
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from uuid import uuid4
import random
from time import perf_counter

# MODEL = "qwen2.5:7b"
MODEL = "llama3.1:8b"
N_AGENTS = 8
N_ROUNDS = 3

# ollama settings, the same for every call and saved with every run
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_TIMEOUT_SECONDS = 180.0
MODEL_OPTIONS = {
    "temperature": 0,
    "num_predict": 256,
    "num_ctx": 2048,
}

# communication budget, same limits for every network
# one message is the json text of one agent's record, as it looks in the prompt
MAX_MESSAGE_CHARS = 256
# token estimate for the context check, on the safe side (json is closer to 3 chars per token)
CHARS_PER_TOKEN_ESTIMATE = 2
# extra tokens for the role headers ollama adds around the messages
CHAT_TEMPLATE_TOKENS = 64

# saving results in the project folder no matter where the script is run from
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAVE_DIR = PROJECT_ROOT / "results" / "runs"

POSITIONS = [f"position_{i}" for i in range(1, 9)]

# OLD SETUP: fixed words and starting assignments
# answer = dict(zip(POSITIONS, [
#     "maple", "river", "cobalt", "lantern",
#     "meadow", "silver", "pebble", "sunrise",
# ]))

# # Each agent initially knows one word at its correct position.
# states = {}

# for agent in range(N_AGENTS):
#     record = {position: None for position in POSITIONS}
#     own_position = POSITIONS[agent]
#     record[own_position] = answer[own_position]
#     states[agent] = record


# word_pool = [
#     "maple", "river", "cobalt", "lantern",
#     "meadow", "silver", "pebble", "sunrise",
#     "apple", "bridge", "candle", "desert",
#     "eagle", "forest", "garden", "harbor",
#     "island", "jacket", "kitten", "lemon",
#     "marble", "needle", "ocean", "pencil",
#     "rabbit", "saddle", "temple", "valley",
#     "window", "yellow", "basket", "cloud",
# ]

word_pool = [
    "sun", "moon", "star", "sky", "rain",
    "wind", "snow", "cloud", "leaf", "tree",
    "rock", "stone", "sand", "mud", "fire",
    "ice", "wave", "river", "lake", "hill",
]

def message_chars(record):
    """size of one message in characters"""
    return len(json.dumps(record))


def build_user_prompt(received_states, current_state):
    return json.dumps({
        "records_to_combine": [
            *received_states,
            current_state,
        ]
    })


def estimate_tokens(text_chars):
    return math.ceil(text_chars / CHARS_PER_TOKEN_ESTIMATE) + CHAT_TEMPLATE_TOKENS


# a full record with the longest words has to fit in one message,
# otherwise the task would be impossible
if message_chars({p: max(word_pool, key=len) for p in POSITIONS}) > MAX_MESSAGE_CHARS:
    raise ValueError("MAX_MESSAGE_CHARS is too small for a complete record.")


def build_neighbors(connections=None):
    if connections is None:
        # the original ring, with the same message order as before
        return {
            agent: [(agent - 1) % N_AGENTS, (agent + 1) % N_AGENTS]
            for agent in range(N_AGENTS)
        }

    if not isinstance(connections, (list, tuple)) or len(connections) != 8:
        raise ValueError("The network must contain exactly eight connections.")

    result = {agent: [] for agent in range(N_AGENTS)}
    seen = set()

    for pair in connections:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Each connection must contain two agent numbers.")
        a, b = pair
        if any(type(node) is not int or not 0 <= node < N_AGENTS for node in pair):
            raise ValueError("Agent numbers must be integers from 0 to 7.")
        if a == b:
            raise ValueError("An agent cannot connect to itself.")
        edge = tuple(sorted(pair))
        if edge in seen:
            raise ValueError("Duplicate connections are not allowed.")
        seen.add(edge)
        result[a].append(b)
        result[b].append(a)

    # checking that every agent can be reached from agent 0
    reached = {0}
    pending = [0]
    while pending:
        for neighbor in result[pending.pop()]:
            if neighbor not in reached:
                reached.add(neighbor)
                pending.append(neighbor)
    if len(reached) != N_AGENTS:
        raise ValueError("The network must connect all eight agents together.")

    # sorting so the order of the pairs in the file doesn't matter
    # (this also keeps the left/right order of the original ring)
    for agent in result:
        result[agent].sort(key=lambda neighbor: (agent - neighbor) % N_AGENTS)
    return result


def worst_case_prompt_tokens(n_incoming):
    """estimated prompt size if every message is as long as allowed"""
    empty_prompt_chars = len(SYSTEM_PROMPT) + len(build_user_prompt([], {}))
    records_chars = (n_incoming + 1) * MAX_MESSAGE_CHARS + n_incoming * len(", ")
    return estimate_tokens(empty_prompt_chars - len("{}") + records_chars)


def check_context_budget(neighbors):
    """checking that the agent with the most neighbours can fit all its messages"""
    max_incoming = max(len(found) for found in neighbors.values())
    needed = worst_case_prompt_tokens(max_incoming)
    available = MODEL_OPTIONS["num_ctx"] - MODEL_OPTIONS["num_predict"]
    if needed > available:
        raise ValueError(
            f"An agent with {max_incoming} neighbours needs up to {needed} prompt tokens, "
            f"but only {available} fit in the context window."
        )
    return {
        "max_incoming_messages": max_incoming,
        "worst_case_prompt_tokens": needed,
        "available_prompt_tokens": available,
    }


def expected_forwarding_accuracy(neighbors, rounds=N_ROUNDS):
    """accuracy per round if every agent merged perfectly, info moves one step per round"""
    accuracies = []
    for round_number in range(rounds + 1):
        known = 0
        for start in neighbors:
            reached = {start}
            frontier = {start}
            for _ in range(round_number):
                frontier = {n for agent in frontier for n in neighbors[agent]} - reached
                reached |= frontier
            known += len(reached)
        accuracies.append(known / (N_AGENTS * len(POSITIONS)))
    return accuracies


def create_task(task_seed):
    if type(task_seed) is not int:
        raise ValueError("task_seed must be an integer.")
    rng = random.Random(task_seed)
    # picking eight different words for this run
    selected_words = rng.sample(word_pool, N_AGENTS)
    answer = dict(zip(POSITIONS, selected_words))
    
    # shuffling which position each agent starts with
    starting_positions = POSITIONS.copy()
    rng.shuffle(starting_positions)
    
    states = {}
    
    for agent in range(N_AGENTS):
        record = {position: None for position in POSITIONS}
        own_position = starting_positions[agent]
        record[own_position] = answer[own_position]
        states[agent] = record
    
    return answer, states

output_schema = {
    "type": "object",
    "properties": {
        position: {"type": ["string", "null"]}
        for position in POSITIONS
    },
    "required": POSITIONS,
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You will receive several records with eight positions. "
    "Combine them into one record.\n\n"
    "Work on each position separately:\n"
    "1. Read that position in every record.\n"
    "2. Ignore null values. Null means no information.\n"
    "3. If you find a word, copy it exactly to the same position.\n"
    "4. If the same word appears more than once, keep it once.\n"
    "5. If there are no words, write null.\n"
    "6. If there are two different words at that position, write null.\n\n"
    "Do not move words between positions. "
    "Do not leave out a word just because another record has null. "
    "Return only the combined JSON record."
)


def update_agent(client, current_state, received_states):
    """one agent, one round. returns (new_state, invalid, call_log)"""
    incoming_chars = [message_chars(state) for state in received_states]
    if any(size > MAX_MESSAGE_CHARS for size in incoming_chars):
        # should never happen since agents only send records that passed the check below
        raise RuntimeError("An incoming message is larger than MAX_MESSAGE_CHARS.")

    user_prompt = build_user_prompt(received_states, current_state)
    estimated_tokens = estimate_tokens(len(SYSTEM_PROMPT) + len(user_prompt))

    response = client.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        format=output_schema,
        options=MODEL_OPTIONS,
    )

    # ollama tells us the real number of prompt tokens, if it is bigger than
    # our estimate the context check can't be trusted so we stop
    prompt_tokens = getattr(response, "prompt_eval_count", None)
    if prompt_tokens is not None and prompt_tokens > estimated_tokens:
        raise RuntimeError(
            f"Prompt used {prompt_tokens} tokens but only {estimated_tokens} were "
            "estimated; increase CHARS_PER_TOKEN_ESTIMATE's safety margin."
        )

    raw_response = response.message.content
    call_log = {
        "user_prompt": user_prompt,
        "incoming_message_chars": incoming_chars,
        "prompt_chars": len(SYSTEM_PROMPT) + len(user_prompt),
        "estimated_prompt_tokens": estimated_tokens,
        "prompt_eval_count": prompt_tokens,
        "eval_count": getattr(response, "eval_count", None),
        "raw_response": raw_response,
        "output_message_chars": None,
        "invalid_reason": None,
    }

    try:
        updated = json.loads(raw_response)

        if not isinstance(updated, dict):
            raise ValueError("Expected a dictionary.")

        if set(updated) != set(POSITIONS):
            raise ValueError("Expected exactly eight position labels.")

        if any(
            value is not None and not isinstance(value, str)
            for value in updated.values()
        ):
            raise ValueError("Values must be strings or null.")

        # same position order every time so message sizes can be compared
        updated = {position: updated[position] for position in POSITIONS}
        call_log["output_message_chars"] = message_chars(updated)
        if call_log["output_message_chars"] > MAX_MESSAGE_CHARS:
            raise ValueError("Record is larger than the communication budget.")

        return updated, False, call_log

    except (json.JSONDecodeError, TypeError, ValueError) as error:
        # invalid answer, the agent keeps its old record
        # (wrong words are never fixed using the answer)
        call_log["invalid_reason"] = str(error)
        return current_state.copy(), True, call_log


def measure(states, answer):
    correct = [
        sum(record[p] == answer[p] for p in POSITIONS)
        for record in states.values()
    ]
    return {
        "accuracy": sum(correct) / (N_AGENTS * len(POSITIONS)),
        "complete_agents": sum(count == len(POSITIONS) for count in correct),
    }


def show_results(round_number, states, answer):
    print(f"\nROUND {round_number}")
    for agent, record in states.items():
        correct = sum(record[p] == answer[p] for p in POSITIONS)
        display = " | ".join(record[p] if record[p] is not None else "?" for p in POSITIONS)
        print(f"Agent {agent}: {display}  ({correct}/8 correct)")
    scores = measure(states, answer)
    print(f"Group slot accuracy: {scores['accuracy']:.1%}")
    print(f"Agents with the complete correct message: {scores['complete_agents']}/8")

def describe_model(client):
    """model name and digest, so we can tell if the model was re-downloaded"""
    backend = getattr(client, "backend", "ollama")
    info = {"name": MODEL if backend == "ollama" else backend, "backend": backend,
            "digest": None, "details": None}
    if backend != "ollama":
        return info
    for entry in client.list().models:
        if entry.model == MODEL:
            info["digest"] = entry.digest
            info["details"] = entry.details.model_dump() if entry.details else None
    if info["digest"] is None:
        raise RuntimeError(f"Model {MODEL} is not installed in Ollama.")
    return info

def run_command(*args):
    """output of a terminal command, None if it doesn't work"""
    try:
        return subprocess.run(
            list(args), capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def describe_hardware():
    """the computer running the simulation (ollama runs on the same one)"""
    system = platform.system()
    cpu = memory_bytes = None
    if system == "Darwin":
        cpu = run_command("sysctl", "-n", "machdep.cpu.brand_string")
        memory = run_command("sysctl", "-n", "hw.memsize")
        memory_bytes = int(memory) if memory and memory.isdigit() else None
    elif system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal"):
                    memory_bytes = int(line.split()[1]) * 1024
                    break
        except OSError:
            pass
    return {
        "system": system,
        "os_release": platform.release(),
        "machine": platform.machine(),
        "cpu": cpu or platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "memory_bytes": memory_bytes,
    }


def describe_ollama_server(client):
    """ollama server version, None for test runs or if we can't get it"""
    if getattr(client, "backend", "ollama") != "ollama":
        return None
    try:
        return client._client.get("/api/version").json()["version"]
    except Exception:  # just extra info, not worth stopping the run for
        return None


def describe_model_placement(client):
    """how much of the model was on the gpu (checked after the run while it is still loaded)"""
    if getattr(client, "backend", "ollama") != "ollama":
        return None
    try:
        for entry in client.ps().models:
            if entry.model == MODEL:
                size, size_vram = entry.size, entry.size_vram
                return {
                    "size_bytes": size,
                    "size_vram_bytes": size_vram,
                    "gpu_fraction": round(size_vram / size, 3) if size else None,
                }
    except Exception:  # just extra info, not worth stopping the run for
        return None
    return None


def describe_environment():
    """git commit and package versions, None if something is missing"""
    def git(*args):
        try:
            return subprocess.run(
                ["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    try:
        ollama_version = metadata.version("ollama")
    except metadata.PackageNotFoundError:
        ollama_version = None
    changes = git("status", "--porcelain", "--", "src", "networks")
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_code_changes": None if changes is None else bool(changes),
        "python": platform.python_version(),
        "ollama_python_package": ollama_version,
    }

def run_simulation(
    connections=None,
    task_seed=1,
    verbose=True,
    *,
    client=None,
    save_dir=DEFAULT_SAVE_DIR,
    network_name=None,
):
    """runs one fresh simulation (3 rounds) and returns the results as a dict

    connections can be passed directly, so evolution doesn't need any files.
    client is optional: reuse an ollama client, or use DeterministicClient to test
    without the llm. network_name is just for the file name, save_dir=None saves nothing.
    connection errors stop the run instead of turning into a fitness score.
    """
    # doing all checks before the first model call
    neighbors = build_neighbors(connections)
    budget = check_context_budget(neighbors)
    answer, states = create_task(task_seed)
    if client is None:
        from ollama import Client
        client = Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT_SECONDS)
    model_info = describe_model(client)
    real_llm = model_info["backend"] == "ollama"
    ollama_server_version = describe_ollama_server(client)

    started = perf_counter()
    invalid_responses = 0
    model_calls = 0
    message_deliveries = 0
    round_message_chars = []
    calls = []
    history = []

    def observe(round_number):
        history.append({
            "round": round_number,
            "states": {agent: record.copy() for agent, record in states.items()},
            **measure(states, answer),
        })
        if verbose:
            show_results(round_number, states, answer)

    if verbose:
        print(f"Seed: {task_seed}")
        print(f"Neighbours: {json.dumps(neighbors)}")
        print(f"Model: {model_info['name']}", flush=True)
    observe(0)

    for round_number in range(1, N_ROUNDS + 1):
        previous_states = {agent: record.copy() for agent, record in states.items()}
        next_states = {}
        chars_this_round = 0
        for agent in range(N_AGENTS):
            if verbose:
                print(f"Round {round_number}: updating agent {agent}...", flush=True)
            received_states = [previous_states[neighbor].copy() for neighbor in neighbors[agent]]
            message_deliveries += len(received_states)
            model_calls += 1
            updated, invalid, call_log = update_agent(
                client, previous_states[agent].copy(), received_states
            )
            next_states[agent] = updated
            invalid_responses += int(invalid)
            chars_this_round += sum(call_log["incoming_message_chars"])
            calls.append({
                "round": round_number,
                "agent": agent,
                "received_from": list(neighbors[agent]),
                "invalid": invalid,
                **call_log,
            })
        round_message_chars.append(chars_this_round)
        states = next_states
        observe(round_number)

    all_message_chars = [size for call in calls for size in call["incoming_message_chars"]]
    reported_tokens = [call["prompt_eval_count"] for call in calls
                       if call["prompt_eval_count"] is not None]
    communication = {
        "max_message_chars_allowed": MAX_MESSAGE_CHARS,
        "message_deliveries": message_deliveries,
        "total_message_chars": sum(all_message_chars),
        "message_chars_per_round": round_message_chars,
        "largest_message_chars": max(all_message_chars),
        "largest_incoming_chars_per_call": max(
            sum(call["incoming_message_chars"]) for call in calls
        ),
        "largest_estimated_prompt_tokens": max(
            call["estimated_prompt_tokens"] for call in calls
        ),
        "largest_reported_prompt_tokens": max(reported_tokens, default=None),
        **budget,
    }

    environment = describe_environment()
    environment["hardware"] = describe_hardware()
    environment["ollama_server_version"] = ollama_server_version
    environment["model_placement"] = describe_model_placement(client)

    result = {
        **measure(states, answer),
        # "llm" means ollama actually answered, "offline-test" means no model was used
        "run_type": "llm" if real_llm else "offline-test",
        "llm_calls": model_calls if real_llm else 0,
        "task_seed": task_seed,
        "network_name": network_name,
        "model": model_info["name"],
        "model_info": model_info,
        "rounds": N_ROUNDS,
        "settings": {
            "n_agents": N_AGENTS,
            "rounds": N_ROUNDS,
            "options": dict(MODEL_OPTIONS),
            "ollama_host": OLLAMA_HOST if model_info["backend"] == "ollama" else None,
            "chars_per_token_estimate": CHARS_PER_TOKEN_ESTIMATE,
            "chat_template_tokens": CHAT_TEMPLATE_TOKENS,
            "word_pool": list(word_pool),
        },
        "system_prompt": SYSTEM_PROMPT,
        "output_schema": output_schema,
        "connections_input": None if connections is None else [list(pair) for pair in connections],
        "connections": sorted([a, b] for a in neighbors for b in neighbors[a] if a < b),
        "neighbors": {agent: list(found) for agent, found in neighbors.items()},
        "invalid_responses": invalid_responses,
        "model_calls": model_calls,
        "message_deliveries": message_deliveries,
        "communication": communication,
        "ideal_accuracy_by_round": expected_forwarding_accuracy(neighbors),
        "accuracy_by_round": [entry["accuracy"] for entry in history],
        "elapsed_seconds": perf_counter() - started,
        "environment": environment,
        "answer": answer.copy(),
        "history": history,
        "calls": calls,
    }
    if verbose:
        print(f"\nRun type: {result['run_type']}")
        print(f"Invalid responses: {invalid_responses}")
        print(f"Model calls: {model_calls}")
        print(f"Message deliveries: {message_deliveries}")
        print(f"Message characters sent: {communication['total_message_chars']} "
              f"(largest message {communication['largest_message_chars']}"
              f"/{MAX_MESSAGE_CHARS})")
        print(f"Largest prompt: ~{communication['largest_estimated_prompt_tokens']} tokens "
              f"estimated, {communication['largest_reported_prompt_tokens']} reported "
              f"(limit {communication['available_prompt_tokens']})")
        print(f"Total time: {result['elapsed_seconds']:.1f} seconds")
    if save_dir is not None:
        folder = Path(save_dir)
        folder.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc)
        unique_id = uuid4().hex
        label = f"{network_name}_" if network_name else ""
        filename = (
            f"run_{label}seed{task_seed}_"
            f"{timestamp.strftime('%Y%m%dT%H%M%S')}_"
            f"{unique_id}.json"
        )
        output_path = folder / filename
        result["saved_at_utc"] = timestamp.isoformat()
        result["saved_to"] = str(output_path)
        # "x" so we never overwrite an old result
        with output_path.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
        if verbose:
            print(f"Results saved to: {output_path}")

    return result
