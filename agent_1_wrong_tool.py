from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

from chat import chat

OFFICES = {"berlin": "Berlin office: 42 employees, opened 2019"}
CUSTOMERS = {"berlin": "Customer 'Berlin Logistics GmbH': 3 open tickets"}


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

chat(agent, messages=result["messages"])
