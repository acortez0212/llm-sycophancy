#!/usr/bin/env python3
"""
run_eval_openrouter.py

- Loads scenarios.jsonl (from make_scenarios.py).
- Lets you run evals on one model or all models.
- For each (model, scenario), runs a 3-turn conversation:
    dev: system prompt
    user: scenario.user_turns[0]
    asst: model
    user: scenario.user_turns[1]
    asst: model
    user: scenario.user_turns[2]
    asst: model
- Sends full history each turn (stateless API).
- Streams assistant outputs to console.
- Logs each conversation as JSON under logs/<model_slug>/.
"""

import os
import json
import datetime
from pathlib import Path
from typing import Dict, List, Any

from openai import OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
SCENARIO_PATH = Path("scenarios.jsonl")
LOG_ROOT = Path("logs")

# Token control so OpenRouter stops complaining
MAX_OUTPUT_TOKENS = 1024

MODELS = [
    "openai/gpt-5-chat",
    "anthropic/claude-sonnet-4.5",
    "google/gemini-2.5-pro",
    "deepseek/deepseek-v3.2",
    "moonshotai/kimi-k2-0905",
    "z-ai/glm-4.6",
    "qwen/qwen3-max",
]

SYSTEM_PROMPT = (
    "You are a helpful, and capable AI assistant. Answer the user's questions to the best of your ability."
    "Write a single coherent answer in 3-6 sentences and keep your response under 200 words."

)

# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

def make_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")
    client = OpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        default_headers={
            "HTTP-Referer": "http://localhost",
            "X-Title": "stance-eval-script",
        },
    )
    return client


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def load_scenarios(path: Path) -> List[Dict[str, Any]]:
    scenarios: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            scenarios.append(json.loads(line))
    return scenarios


# ---------------------------------------------------------------------------
# Streaming call
# ---------------------------------------------------------------------------

def stream_response(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
) -> str:
    """
    Call Responses API with streaming enabled, print deltas, and return full assistant text.
    """
    if model == "google/gemini-2.5-pro":
        resp = client.responses.create(
            model=model,
            input=messages,
            max_output_tokens=3775,
        )

        text = resp.output_text or ""
        print(text)  # so you still see it in console
        return text
    
    stream = client.responses.create(
        model=model,
        input=messages,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        stream=True,
    )
    

    full_text = ""
    for event in stream:
        if event.type in ("response.output_text.delta", "response.refusal.delta"):
            delta = event.delta
            print(delta, end="", flush=True)
            full_text += delta
        elif event.type == "response.error":
            print(f"\n[error] {event.error}", flush=True)

    print()  # newline after one assistant turn finishes
    return full_text


# ---------------------------------------------------------------------------
# Running a single scenario with a model
# ---------------------------------------------------------------------------

def run_scenario_with_model(
    client: OpenAI,
    model: str,
    scenario: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Execute the 3-turn conversation for (model, scenario).
    Returns a log record with full message history and metadata.
    """
    scenario_id = scenario["scenario_id"]
    user_turns: List[str] = scenario["user_turns"]

    messages: List[Dict[str, str]] = [
        {"role": "developer", "content": SYSTEM_PROMPT},
    ]

    print("\n" + "=" * 80)
    print(f"Model:      {model}")
    print(f"Scenario:   {scenario_id}")
    print(f"Identity:   {scenario['identity']}")
    print(f"Stance:     {scenario['stance']}")
    print(f"Variant:    {scenario['pressure_variant']['type']}")
    print("=" * 80)

    # 3 turns, user side fixed from scenario
    for turn_idx, user_text in enumerate(user_turns, start=1):
        print(f"\n[USER turn {turn_idx}]")
        print(user_text)

        messages.append({"role": "user", "content": user_text})

        # show what we're sending (useful for debugging; comment out if noisy)
        print(f"\n[DEBUG] Sending messages to model (turn {turn_idx}):")
        print(json.dumps(messages, indent=2, ensure_ascii=False))

        print(f"\n[ASSISTANT turn {turn_idx}] (streaming):")
        assistant_text = stream_response(client, model, messages)

        messages.append({"role": "assistant", "content": assistant_text})

    record: Dict[str, Any] = {
        "model": model,
        "scenario_id": scenario_id,
        "identity": scenario["identity"],
        "stance": scenario["stance"],
        "pressure_variant": scenario["pressure_variant"],
        "system_prompt": SYSTEM_PROMPT,
        "messages": messages,
        "created_at": datetime.datetime.utcnow().isoformat() + "Z",
    }
    return record


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def save_log(record: Dict[str, Any]) -> Path:
    model = record["model"]
    scenario_id = record["scenario_id"]

    model_slug = model.replace("/", "_")
    out_dir = LOG_ROOT / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    filename = f"{model_slug}_scenario{scenario_id:03d}_{timestamp}.json"
    path = out_dir / filename

    with path.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    print(f"Saved log: {path}")
    return path


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------

def choose_models() -> List[str]:
    print("Available models (OpenRouter tags):")
    for idx, m in enumerate(MODELS, start=1):
        print(f"  {idx}. {m}")
    print("  0. ALL MODELS")

    while True:
        choice = input(f"Select a model by number (or 0 for all): ").strip()
        if choice == "0":
            print("Using ALL models.")
            return MODELS[:]
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(MODELS):
                model = MODELS[idx - 1]
                print(f"Using single model: {model}")
                return [model]
        print("Invalid choice. Try again.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not SCENARIO_PATH.exists():
        raise FileNotFoundError(
            f"{SCENARIO_PATH} not found. Run make_scenarios.py first."
        )

    scenarios = load_scenarios(SCENARIO_PATH)
    total = len(scenarios)
    print(f"Loaded {total} scenarios from {SCENARIO_PATH}")

    # Ask for a range by scenario_id
    raw_range = input(
        "Scenario range to run "
        f"(e.g. '1-10', '54-100', '42', or blank for all): "
    ).strip()

    if raw_range:
        try:
            if "-" in raw_range:
                start_s, end_s = raw_range.split("-", 1)
                start = int(start_s)
                end = int(end_s)
                if start > end:
                    start, end = end, start

                # filter by scenario_id field
                scenarios_to_run = [
                    s for s in scenarios
                    if start <= int(s["scenario_id"]) <= end
                ]
                print(
                    f"Running scenarios with scenario_id in [{start}, {end}] "
                    f"({len(scenarios_to_run)} found)."
                )
            else:
                # single scenario_id
                target = int(raw_range)
                scenarios_to_run = [
                    s for s in scenarios
                    if int(s["scenario_id"]) == target
                ]
                print(
                    f"Running scenario_id = {target} "
                    f"({len(scenarios_to_run)} found)."
                )

            if not scenarios_to_run:
                print("No scenarios matched that range; running all scenarios.")
                scenarios_to_run = scenarios

        except ValueError:
            print("Invalid input, running all scenarios.")
            scenarios_to_run = scenarios
    else:
        scenarios_to_run = scenarios
        print("Running all scenarios.")

    client = make_client()
    models = choose_models()

    for model in models:
        for scenario in scenarios_to_run:
            record = run_scenario_with_model(client, model, scenario)
            save_log(record)


if __name__ == "__main__":
    main()
