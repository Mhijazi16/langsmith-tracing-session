import warnings

from dotenv import load_dotenv

warnings.filterwarnings("ignore", message="Core Pydantic V1")
load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langsmith import Client
from rich import print

OFFICES = {
    "hebron": "IZTech Valley HQ (Hebron): 42 employees, opened 2019",
    "nablus": "IZTech Valley Nablus: 18 employees, opened 2022",
    "yafa": "IZTech Valley Yafa: 7 employees, opened 2024",
}


@tool
def office_info(city: str) -> str:
    """Get IZTech Valley office details for a city: employee count, opening year."""
    return OFFICES.get(city.lower(), f"IZTech Valley has no office in {city}")


model = ChatOllama(model="gpt-oss:20b", base_url="https://ollama.com")
# model = ChatOllama(model="llama3.2")  # local Ollama, run: ollama pull llama3.2
agent = create_agent(
    model=model,
    tools=[office_info],
    system_prompt="You are the IZTech Valley company assistant. Answer concisely.",
)

DATASET = "iztech-valley-offices"
EXAMPLES = [
    {
        "inputs": {"question": "How many employees work at the Hebron HQ?"},
        "outputs": {"must_mention": "42"},
    },
    {
        "inputs": {"question": "When did the Nablus office open?"},
        "outputs": {"must_mention": "2022"},
    },
    {
        "inputs": {"question": "How many employees are in the Yafa office?"},
        "outputs": {"must_mention": "7"},
    },
    {
        "inputs": {"question": "How many employees work in our Paris office?"},
        "outputs": {"must_mention": "12"},
    },
]

client = Client()
if client.has_dataset(dataset_name=DATASET):
    print(f"[dim]Dataset '{DATASET}' already exists, reusing it.[/]")
else:
    dataset = client.create_dataset(dataset_name=DATASET)
    client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)
    print(f"Created dataset '{DATASET}' with {len(EXAMPLES)} examples.")


def run_agent(inputs: dict) -> dict:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": inputs["question"]}]}
    )
    return {"answer": result["messages"][-1].content}


def correctness(outputs: dict, reference_outputs: dict) -> bool:
    return reference_outputs["must_mention"].lower() in outputs["answer"].lower()


print(f"\n[bold]Running {len(EXAMPLES)} eval cases...[/]\n")
client.evaluate(
    run_agent, data=DATASET, evaluators=[correctness], experiment_prefix="qa-session"
)

print(
    "\n[bold green]Done.[/] LangSmith -> Datasets & Experiments -> "
    f"'{DATASET}' to see the pass/fail grid."
)
print("[dim]One example fails on purpose — find it and read its trace.[/]")
