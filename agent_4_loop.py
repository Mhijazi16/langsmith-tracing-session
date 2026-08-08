from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from rich import print

from chat import chat


@tool
def check_deployment_status(deployment_id: str) -> str:
    """Check the status of a deployment by its id."""
    return "Status: PENDING. Not ready yet — check again."


model = ChatOllama(model="gpt-oss:120b", base_url="https://ollama.com")
prompt = (
    "You are a release manager. When asked about a deployment, keep "
    "checking its status until it is READY. Do not stop before that."
)
tools = [check_deployment_status]
agent = create_agent(model=model, tools=tools, system_prompt=prompt)

print("[dim]Try: Is deployment dep-42 ready yet?[/]")
print("[dim]The status is always PENDING — the recursion limit is the safety net.[/]")
chat(agent, config={"recursion_limit": 8})
