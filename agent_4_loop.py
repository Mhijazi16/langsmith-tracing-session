"""Agent 4 — the infinite loop (runaway agent).

THE BUG: the prompt says "keep checking until the deployment is READY",
but the status endpoint always returns PENDING. The model obediently
loops: check -> PENDING -> check -> PENDING -> ...

Without a limit this burns tokens (= money) forever. recursion_limit is
the safety net: it kills the run after N steps with GraphRecursionError.

QA lesson: look at the trace waterfall — the same tool call repeated over
and over, token count climbing. Cost is a testable quality attribute.
"""
from dotenv import load_dotenv; load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langgraph.errors import GraphRecursionError
from rich import print

call_count = 0


@tool
def check_deployment_status(deployment_id: str) -> str:
    """Check the status of a deployment by its id."""
    global call_count
    call_count += 1
    return "Status: PENDING. Not ready yet — check again."


model = ChatOllama(model="gpt-oss:120b", base_url="https://ollama.com")

# BUG: no exit condition for the "never succeeds" case.
prompt = ("You are a release manager. When asked about a deployment, keep "
          "checking its status until it is READY. Do not stop before that.")

tools = [check_deployment_status]

agent = create_agent(model=model, tools=tools, system_prompt=prompt)

question = "Is deployment dep-42 ready yet?"
print(f"\n[bold blue]Question:[/] {question}")

try:
    # The safety net: without this, the loop only ends when tokens run out.
    agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": 8},
    )
    print("[yellow]The model gave up on its own this run — rerun to see the loop.[/]")
except GraphRecursionError:
    print("\n[bold red]GraphRecursionError:[/] hit the recursion limit.")
    print(f"The tool was called [bold]{call_count} times[/] — always PENDING.")
    print("[dim]In the trace: the same span, over and over. Check the token count.[/]")
