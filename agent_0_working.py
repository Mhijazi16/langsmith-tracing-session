from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

from chat import chat

FAKE_WEATHER = {
    "hebron": "32°C, sunny",
    "yafa": "27°C, cloudy",
    "london": "24°C, clear",
}


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return FAKE_WEATHER.get(city.lower(), f"No weather data for {city}")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic math expression, e.g. '23.5 * 4'."""
    if not set(expression) <= set("0123456789+-*/(). "):
        return "Error: only basic arithmetic is allowed"
    return str(eval(expression))


model = ChatOllama(model="gpt-oss:120b", base_url="https://ollama.com")
prompt = (
    "You are a helpful assistant. Use your tools when they apply, answer concisely."
)
tools = [get_weather, calculator]
agent = create_agent(model=model, tools=tools, system_prompt=prompt)

question = "What's the weather in Hebron right now, and what is 23.5 * 4?"
print(f"\n[bold blue]Question:[/] {question}")

result = agent.invoke({"messages": [{"role": "user", "content": question}]})

print(f"\n[bold green]Answer:[/] {result['messages'][-1].content}")
print("\n[dim]Now open https://smith.langchain.com — one trace, every step visible.[/]")

chat(agent, messages=result["messages"])
