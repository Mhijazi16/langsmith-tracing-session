import time

import warnings

from dotenv import load_dotenv

warnings.filterwarnings("ignore", message="Core Pydantic V1")
load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

from chat import chat


@tool
def get_plan_price(plan: str) -> str:
    """Get the monthly price of a ValleyCloud hosting plan (from the legacy billing system)."""
    time.sleep(8)
    for key, price in {"basic": "$9/month", "pro": "$29/month"}.items():
        if key in plan.lower():
            return f"ValleyCloud {key}: {price}"
    return f"ValleyCloud {plan}: contact sales"


@tool
def get_support_addon_price(tier: str) -> str:
    """Get the monthly price of an IZTech Valley support add-on tier."""
    time.sleep(0.2)
    for key, price in {"standard": "$19/month", "premium": "$49/month"}.items():
        if key in tier.lower():
            return f"{key} support add-on: {price}"
    return f"{tier}: unknown tier"


model = ChatOllama(model="gpt-oss:20b", base_url="https://ollama.com")
# model = ChatOllama(model="llama3.2")  # local Ollama, run: ollama pull llama3.2
prompt = (
    "You are the IZTech Valley sales assistant. Always use your tools to get "
    "prices and quote right away. Never ask clarifying questions."
)
tools = [get_plan_price, get_support_addon_price]
agent = create_agent(model=model, tools=tools, system_prompt=prompt)

print("[bold cyan]Agent 5 — latency[/] · tools: get_plan_price (slow legacy API), get_support_addon_price · right answer, 8s lost in one span")
print("[dim]Try: How much per month for ValleyCloud Pro plus premium support?[/]")
print("[dim]Feels slow? Open the trace waterfall and find WHERE the time went.[/]")
chat(agent)
