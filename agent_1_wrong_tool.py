"""Agent 1 — wrong tool choice.

THE BUG: the two tool descriptions were accidentally swapped.
The code runs without errors, the tools themselves work perfectly —
but the model reads DESCRIPTIONS to pick a tool, so it calls the wrong
one and answers from the wrong data.

QA lesson: a "passing" run is not the same as a correct run — you catch
this in the trace, not in the exit code.
"""
from dotenv import load_dotenv; load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

OFFICES = {"berlin": "Berlin office: 42 employees, opened 2019"}
CUSTOMERS = {"berlin": "Customer 'Berlin Logistics GmbH': 3 open tickets"}


# The descriptions below are swapped — a one-line copy/paste mistake.
@tool
def office_info(city: str) -> str:
    """Look up a CUSTOMER account and their support tickets by name."""
    return OFFICES.get(city.lower(), f"No office found in {city}")


@tool
def customer_lookup(name: str) -> str:
    """Get company OFFICE details: employee count, opening year, location."""
    return CUSTOMERS.get(name.lower(), f"No customer named {name}")


model = ChatOllama(model="gpt-oss:120b", base_url="https://ollama.com")

prompt = "You are an internal company assistant. Use your tools."

tools = [office_info, customer_lookup]

agent = create_agent(model=model, tools=tools, system_prompt=prompt)

question = "How many employees does our Berlin office have?"
print(f"\n[bold blue]Question:[/] {question}")

result = agent.invoke({"messages": [{"role": "user", "content": question}]})

print(f"\n[bold green]Answer:[/] {result['messages'][-1].content}")
print("\n[yellow]In the trace: WHICH tool got called, and why?[/]")
print("[dim]The model trusted the (swapped) descriptions, not the tool names.[/]")
