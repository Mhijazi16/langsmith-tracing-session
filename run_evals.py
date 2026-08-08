"""Evals — turning "looks fine to me" into a test suite.

Tracing shows you ONE run. Evals run the agent against a DATASET of known
question/answer pairs and score every run — exactly like a regression
suite, except the assertions have to tolerate fuzzy output.

This uploads a small dataset to LangSmith, runs Agent 0 against it, and
scores each answer with a simple evaluator. Results appear in LangSmith
under Datasets & Experiments.
"""
from langsmith import Client

from agent_0_working import build_agent
from common import console, header

DATASET = "qa-session-weather"

EXAMPLES = [
    {"inputs": {"question": "What's the weather in Izmir?"}, "outputs": {"must_mention": "32"}},
    {"inputs": {"question": "What's the weather in Istanbul?"}, "outputs": {"must_mention": "cloudy"}},
    {"inputs": {"question": "What is 12 * 12?"}, "outputs": {"must_mention": "144"}},
    {"inputs": {"question": "What's the weather in Ankara?"}, "outputs": {"must_mention": "24"}},
    # This one is designed to FAIL: the agent has no data for Paris, so a
    # correct agent says "no data" — and can never mention 19.
    {"inputs": {"question": "What's the weather in Paris?"}, "outputs": {"must_mention": "19"}},
]


def ensure_dataset(client: Client) -> None:
    """Create the dataset only once — safe to re-run during the demo."""
    if client.has_dataset(dataset_name=DATASET):
        console.print(f"[dim]Dataset '{DATASET}' already exists, reusing it.[/]")
        return
    dataset = client.create_dataset(dataset_name=DATASET)
    client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)
    console.print(f"Created dataset '{DATASET}' with {len(EXAMPLES)} examples.")


def run_agent(inputs: dict) -> dict:
    """The 'system under test': wraps Agent 0 into a plain function."""
    agent = run_agent.agent
    result = agent.invoke({"messages": [{"role": "user", "content": inputs["question"]}]})
    return {"answer": result["messages"][-1].content}


def correctness(outputs: dict, reference_outputs: dict) -> bool:
    """A fuzzy assertion: does the answer mention the expected fact?"""
    return reference_outputs["must_mention"].lower() in outputs["answer"].lower()


def main() -> None:
    header(
        "Evals — the agent's regression suite",
        f"Run Agent 0 against {len(EXAMPLES)} known cases and score every answer.",
    )
    client = Client()
    ensure_dataset(client)
    run_agent.agent = build_agent()  # build once, reuse across examples

    results = client.evaluate(
        run_agent,
        data=DATASET,
        evaluators=[correctness],
        experiment_prefix="qa-session",
    )
    console.print(
        "\n[bold green]Done.[/] Open LangSmith → Datasets & Experiments → "
        f"'{DATASET}' to inspect the scores.\n"
        "[dim]One example fails on purpose — find it and read its trace.[/]"
    )
    return results


if __name__ == "__main__":
    main()
