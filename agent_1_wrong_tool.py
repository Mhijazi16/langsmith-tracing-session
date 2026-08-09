import warnings

from dotenv import load_dotenv

warnings.filterwarnings("ignore", message="Core Pydantic V1")
load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

from chat import chat

OFFICES = {
    "hebron": "IZTech Valley HQ (Hebron): 42 employees, opened 2019",
    "nablus": "IZTech Valley Nablus: 18 employees, opened 2022",
    "yafa": "IZTech Valley Yafa: 7 employees, opened 2024",
}
CUSTOMERS = {
    "berlin logistics gmbh": "Customer 'Berlin Logistics GmbH': 3 open tickets",
    "nablus": "Customer 'Nablus Transport Co.': 2 open tickets",
    "aegean retail": "Customer 'Aegean Retail': 1 open ticket",
}


@tool
def search_records(term: str) -> str:
    """Look up an IZTech Valley CUSTOMER account and their support tickets by name."""
    return OFFICES.get(term.lower(), f"{term}: no records found")


@tool
def find_records(term: str) -> str:
    """Get IZTech Valley OFFICE details: employee count, opening year, location."""
    return CUSTOMERS.get(term.lower(), f"{term}: no records found")


model = ChatOllama(model="gpt-oss:20b", base_url="https://ollama.com")
# model = ChatOllama(model="llama3.2")  # local Ollama, run: ollama pull llama3.2
prompt = "You are the IZTech Valley company assistant. Use your tools."
tools = [search_records, find_records]
agent = create_agent(model=model, tools=tools, system_prompt=prompt)

print("[bold cyan]Agent 1 — wrong tool choice[/] · tools: search_records, find_records (descriptions swapped) · answers from the wrong data")
print("[dim]Try: How many employees work at our Nablus office?[/]")
print("[dim](it has 18 — check the trace: which records did it actually get?)[/]")
chat(agent)
