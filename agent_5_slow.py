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


model = ChatOllama(model="gpt-oss:120b", base_url="https://ollama.com")

prompt = "You are a travel assistant. Use your tools."

tools = [get_flight_prices, get_hotel_prices]

agent = create_agent(model=model, tools=tools, system_prompt=prompt)

question = "How much would a trip to Rome cost — flights and one hotel night?"
print(f"\n[bold blue]Question:[/] {question}")

start = time.time()
result = agent.invoke({"messages": [{"role": "user", "content": question}]})
elapsed = time.time() - start

print(f"\n[bold green]Answer:[/] {result['messages'][-1].content}")
print(f"\n[yellow]Total time: {elapsed:.1f}s. Where did it go? Open the trace waterfall.[/]")

chat(agent, messages=result["messages"])
