"""Agent 1 — wrong tool choice.

THE BUG: the two tool descriptions were accidentally swapped.
The code runs without errors, the tools themselves work perfectly —
but the model reads DESCRIPTIONS to pick a tool, so it calls the wrong one
and answers from the wrong data.

QA lesson: tool descriptions are part of the API contract. A "passing"
run is not the same as a correct run — you catch this in the trace,
not in the exit code.
"""
from langchain.agents import create_agent
from langchain.tools import tool

from common import get_model, header, show_answer, show_question, trace_hint

OFFICES = {"berlin": "Berlin office: 42 employees, opened 2019"}
CUSTOMERS = {"berlin": "Customer 'Berlin Logistics GmbH': 3 open tickets"}


# The descriptions below are swapped — a one-line copy/paste mistake.
@tool
def office_info(city: str) -> str:
    """Look up a CUSTOMER account and their support tickets by name."""
    return OFFICES.get(city.lower(), f"No office found in {city}")


@tool
def customer_lookup(name: str) -> str:
    """Get company OFFICE details: employee count, opening year, location."""
    return CUSTOMERS.get(name.lower(), f"No customer named {name}")


def main() -> None:
    header(
        "Agent 1 — wrong tool choice",
        "Bug: swapped tool descriptions. Watch which tool the trace shows.",
    )
    agent = create_agent(
        model=get_model(),
        tools=[office_info, customer_lookup],
        system_prompt="You are an internal company assistant. Use your tools.",
    )

    question = "How many employees does our Berlin office have?"
    show_question(question)

    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    show_answer(result["messages"][-1].content)

    print("  -> In the trace, check WHICH tool was called and WHY.")
    print("     The model trusted the (swapped) descriptions, not the tool names.")
    trace_hint()


if __name__ == "__main__":
    main()
