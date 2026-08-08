from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

from chat import chat

KNOWLEDGE_BASE = {
    "pricing": "Basic plan: $9/month. Pro plan: $29/month. Enterprise: contact sales.",
    "support": "Support is available 24/7 via chat for Pro and Enterprise plans.",
    "onboarding": "New accounts get a 14-day free trial of the Pro plan.",
}


@tool
def search_knowledge_base(topic: str) -> str:
    """Search the company knowledge base for a topic."""
    for key, doc in KNOWLEDGE_BASE.items():
        if key in topic.lower():
            return doc
    return "No documents found for this topic."


model = ChatOllama(model="gpt-oss:120b", base_url="https://ollama.com")
prompt = "You are a customer support agent. Answer using the knowledge base."
tools = [search_knowledge_base]
agent = create_agent(model=model, tools=tools, system_prompt=prompt)

print("[dim]Try: A customer paid for Pro 20 days ago and wants a refund. Are they eligible?[/]")
print("[dim]The KB has no refund policy — watch the agent decide anyway.[/]")
chat(agent)
