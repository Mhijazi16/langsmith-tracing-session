"""Agent 4 — the infinite loop (runaway agent).

THE BUG: the system prompt says "keep checking until the deployment is
READY", but the status endpoint always returns PENDING. The model
obediently loops: call tool -> PENDING -> call tool -> PENDING -> ...

Without a limit this burns tokens (= money) forever. The recursion_limit
is the safety net: it kills the run after N steps with GraphRecursionError.

QA lesson: open the trace and look at the waterfall — the same tool call
repeated over and over, and the token counter climbing with each step.
Cost is a testable quality attribute.
"""
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.errors import GraphRecursionError

from common import console, get_model, header, show_question, trace_hint

calls = {"count": 0}


@tool
def check_deployment_status(deployment_id: str) -> str:
    """Check the status of a deployment by its id."""
    calls["count"] += 1
    return "Status: PENDING. Not ready yet — check again."


def main() -> None:
    header(
        "Agent 4 — the infinite loop",
        "A tool that never succeeds + a prompt that never gives up.",
    )
    agent = create_agent(
        model=get_model(),
        tools=[check_deployment_status],
        # BUG: no exit condition for the "never succeeds" case.
        system_prompt=(
            "You are a release manager. When asked about a deployment, keep "
            "checking its status until it is READY. Do not stop before that."
        ),
    )

    question = "Is deployment dep-42 ready yet?"
    show_question(question)

    try:
        # The safety net: without this, the loop only ends when tokens run out.
        agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"recursion_limit": 8},
        )
        console.print("[yellow]The model gave up on its own this run — rerun to see the loop.[/]")
    except GraphRecursionError:
        console.print("\n[bold red]GraphRecursionError:[/] hit the recursion limit.")
        console.print(f"The tool was called [bold]{calls['count']} times[/] and always said PENDING.")
        print("  -> In the trace: the same span, over and over. Check the token count.")
    trace_hint()


if __name__ == "__main__":
    main()
