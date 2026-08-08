"""Agent 0 — a healthy, working agent. The anatomy lesson.

An "agent" is just: a model + a prompt + tools, in a loop.
The model reads the question, decides if it needs a tool, calls it,
reads the result, and repeats until it can answer. Every one of those
steps becomes a span in the LangSmith trace.
"""
from dotenv import load_dotenv; load_dotenv()  # reads .env: API keys + tracing on
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

# ------------------------------------------------------------- 1. TOOLS
# A tool is a plain Python function. The @tool decorator exposes it to the
# model. The DOCSTRING is what the model reads to decide when to use it —
# it is part of your API contract, not just documentation.

FAKE_WEATHER = {"izmir": "32°C, sunny", "istanbul": "27°C, cloudy", "ankara": "24°C, clear"}


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return FAKE_WEATHER.get(city.lower(), f"No weather data for {city}")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic math expression, e.g. '23.5 * 4'."""
    if not set(expression) <= set("0123456789+-*/(). "):
        return "Error: only basic arithmetic is allowed"
    return str(eval(expression))  # fine for a demo — never do this in prod

# ------------------------------------------------- 2. THE AGENT RECIPE
# model + prompt + tools -> agent. That's the whole thing.

model = ChatOllama(model="gpt-oss:120b", base_url="https://ollama.com")

prompt = "You are a helpful assistant. Use your tools when they apply, answer concisely."

tools = [get_weather, calculator]

agent = create_agent(model=model, tools=tools, system_prompt=prompt)

# ------------------------------------------------------------- 3. RUN IT
# This question needs BOTH tools, so the trace shows the full loop.
# Agents speak in chat messages: a list of messages in, the full
# conversation (including tool calls) out. Last message = final answer.

question = "What's the weather in Izmir right now, and what is 23.5 * 4?"
print(f"\n[bold blue]Question:[/] {question}")

result = agent.invoke({"messages": [{"role": "user", "content": question}]})

print(f"\n[bold green]Answer:[/] {result['messages'][-1].content}")
print("\n[dim]Now open https://smith.langchain.com — one trace, every step visible.[/]")
