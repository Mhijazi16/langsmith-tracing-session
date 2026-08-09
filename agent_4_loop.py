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
def check_deployment_status(deployment_id: str) -> str:
    """Check the status of a ValleyCloud deployment by its id."""
    return "Status: PENDING. Not ready yet — check again."


model = ChatOllama(model="gpt-oss:20b", base_url="https://ollama.com")
# model = ChatOllama(model="llama3.2")  # local Ollama, run: ollama pull llama3.2
prompt = (
    "You are the IZTech Valley release manager. When asked about a deployment, "
    "keep checking its status until it is READY. Do not stop before that."
)
tools = [check_deployment_status]
agent = create_agent(model=model, tools=tools, system_prompt=prompt)

print("[bold cyan]Agent 4 — infinite loop[/] · tool: check_deployment_status (always PENDING) · loops until the recursion limit")
print("[dim]Try: Is the valleycloud-web v2.4 deployment ready yet?[/]")
print("[dim]The status is always PENDING — the recursion limit is the safety net.[/]")
chat(agent, config={"recursion_limit": 8})
