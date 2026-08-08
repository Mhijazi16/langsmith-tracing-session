"""Evals — turning "looks fine to me" into a test suite.

Tracing shows you ONE run. Evals run the agent against a DATASET of known
question/answer pairs and score every run — a regression suite where the
assertions have to tolerate fuzzy output.

This uploads a small dataset to LangSmith, runs the weather agent against
it, and scores each answer. Results: LangSmith -> Datasets & Experiments.
"""
from dotenv import load_dotenv; load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langsmith import Client
from rich import print

# --- the system under test: same weather agent as agent_0_working.py ---
FAKE_WEATHER = {"izmir": "32°C, sunny", "istanbul": "27°C, cloudy", "ankara": "24°C, clear"}


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return FAKE_WEATHER.get(city.lower(), f"No weather data for {city}")


model = ChatOllama(model="gpt-oss:120b", base_url="https://ollama.com")
agent = create_agent(model=model, tools=[get_weather],
                     system_prompt="You are a helpful assistant. Answer concisely.")

# --- the dataset: question in, expected fact out ---
DATASET = "qa-session-weather"
EXAMPLES = [
    {"inputs": {"question": "What's the weather in Izmir?"}, "outputs": {"must_mention": "32"}},
    {"inputs": {"question": "What's the weather in Istanbul?"}, "outputs": {"must_mention": "cloudy"}},
    {"inputs": {"question": "What's the weather in Ankara?"}, "outputs": {"must_mention": "24"}},
    # This one FAILS by design: there is no Paris data, so a correct agent
    # says "no data" — and can never mention 19. Find it in the results.
    {"inputs": {"question": "What's the weather in Paris?"}, "outputs": {"must_mention": "19"}},
]

client = Client()
if client.has_dataset(dataset_name=DATASET):  # safe to re-run during the demo
    print(f"[dim]Dataset '{DATASET}' already exists, reusing it.[/]")
else:
    dataset = client.create_dataset(dataset_name=DATASET)
    client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)
    print(f"Created dataset '{DATASET}' with {len(EXAMPLES)} examples.")


# evaluate() needs two functions: how to RUN the agent, and how to SCORE it.
def run_agent(inputs: dict) -> dict:
    result = agent.invoke({"messages": [{"role": "user", "content": inputs["question"]}]})
    return {"answer": result["messages"][-1].content}


def correctness(outputs: dict, reference_outputs: dict) -> bool:
    """A fuzzy assertion: does the answer mention the expected fact?"""
    return reference_outputs["must_mention"].lower() in outputs["answer"].lower()


print(f"\n[bold]Running {len(EXAMPLES)} eval cases...[/]\n")
client.evaluate(run_agent, data=DATASET, evaluators=[correctness],
                experiment_prefix="qa-session")

print("\n[bold green]Done.[/] LangSmith -> Datasets & Experiments -> "
      f"'{DATASET}' to see the pass/fail grid.")
print("[dim]One example fails on purpose — find it and read its trace.[/]")
