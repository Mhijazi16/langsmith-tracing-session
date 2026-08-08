import time

from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

from chat import chat


@tool
def get_flight_prices(destination: str) -> str:
    """Get current flight prices to a destination."""
    time.sleep(8)
    return f"Flights to {destination}: from $420 round trip."


@tool
def get_hotel_prices(city: str) -> str:
    """Get hotel prices per night in a city."""
    time.sleep(0.2)
    return f"Hotels in {city}: from $60/night."


model = ChatOllama(model="gpt-oss:20b", base_url="https://ollama.com")
prompt = (
    "You are a travel assistant. Always use your tools to get prices and give "
    "a rough estimate right away. Never ask clarifying questions."
)
tools = [get_flight_prices, get_hotel_prices]
agent = create_agent(model=model, tools=tools, system_prompt=prompt)

print("[dim]Try: How much would a trip to Rome cost — flights and one hotel night?[/]")
print("[dim]Feels slow? Open the trace waterfall and find WHERE the time went.[/]")
chat(agent)
