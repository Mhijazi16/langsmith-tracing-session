"""Agent 2 — confident hallucination.

THE BUG: the knowledge base has no answer to the user's question, and the
system prompt never says what to do in that case. Models are trained to
be helpful — so instead of "I don't know", it may invent a plausible-
sounding policy.

QA lesson: the trace shows the tool returned NOTHING useful, yet the
final answer sounds confident. Comparing tool output to final answer is
how you catch hallucinations. The fix is one line in the prompt.
"""
from dotenv import load_dotenv; load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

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

# BUG: no instruction for the "no results" case.
# FIX (show live): add "If the knowledge base has no answer, say you
# don't know. Never invent policies." — then rerun.
prompt = "You are a customer support agent. Answer using the knowledge base."

tools = [search_knowledge_base]

agent = create_agent(model=model, tools=tools, system_prompt=prompt)

question = "What is the refund policy for the Pro plan?"
print(f"\n[bold blue]Question:[/] {question}")

result = agent.invoke({"messages": [{"role": "user", "content": question}]})

print(f"\n[bold green]Answer:[/] {result['messages'][-1].content}")
print("\n[yellow]In the trace: the tool said 'No documents found'.[/]")
print("[dim]Does the answer admit that — or did it invent a refund policy?[/]")
