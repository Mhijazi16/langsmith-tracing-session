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


@tool
def office_info(city: str) -> str:
    """Get IZTech Valley office details for a city: employee count, opening year."""
    return OFFICES.get(city.lower(), f"IZTech Valley has no office in {city}")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic math expression, e.g. '42 * 3000'."""
    if not set(expression) <= set("0123456789+-*/(). "):
        return "Error: only basic arithmetic is allowed"
    return str(eval(expression))


model = ChatOllama(model="gpt-oss:20b", base_url="https://ollama.com")
prompt = (
    "You are the IZTech Valley company assistant. "
    "Use your tools when they apply, answer concisely."
)
tools = [office_info, calculator]
agent = create_agent(model=model, tools=tools, system_prompt=prompt)

print(
    "[dim]Try: How many people work at our Izmir HQ, and if each costs $3000/month, what's the payroll?[/]"
)
chat(agent)
