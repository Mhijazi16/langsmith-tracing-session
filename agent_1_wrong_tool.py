from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

from chat import chat

OFFICES = {
    "izmir": "IZTech Valley HQ (Izmir): 42 employees, opened 2019",
    "istanbul": "IZTech Valley Istanbul: 18 employees, opened 2022",
    "ankara": "IZTech Valley Ankara: 7 employees, opened 2024",
}
CUSTOMERS = {
    "berlin logistics gmbh": "Customer 'Berlin Logistics GmbH': 3 open tickets",
    "istanbul": "Customer 'Istanbul Ferry Co.': 2 open tickets",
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
prompt = "You are the IZTech Valley company assistant. Use your tools."
tools = [search_records, find_records]
agent = create_agent(model=model, tools=tools, system_prompt=prompt)

print("[dim]Try: How many employees work at our Istanbul office?[/]")
print("[dim](it has 18 — check the trace: which records did it actually get?)[/]")
chat(agent)
