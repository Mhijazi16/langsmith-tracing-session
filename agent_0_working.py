"""Agent 0 — a healthy, working agent. The anatomy lesson.

An "agent" is just: a model + tools + a loop.
The model reads the question, decides if it needs a tool, calls it,
reads the result, and repeats until it can answer. Every one of those
steps becomes a span in the LangSmith trace.
"""
from langchain.agents import create_agent
from langchain.tools import tool

from common import get_model, header, show_answer, show_question, trace_hint

# ---------------------------------------------------------------- 1. TOOLS
# A tool is a plain Python function. The @tool decorator exposes it to the
# model. The DOCSTRING is what the model reads to decide when to use it —
# it is part of your API contract, not just documentation.

FAKE_WEATHER = {"izmir": "32°C, sunny", "istanbul": "27°C, cloudy", "ankara": "24°C, clear"}


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return FAKE_WEATHER.get(city.lower(), f"No weather data for {city}")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic math expression, e.g. '23.5 * 4'."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Error: only basic arithmetic is allowed"
    return str(eval(expression))  # fine for a demo — never do this in prod


# ---------------------------------------------------------------- 2. AGENT
# create_agent wires the model and tools into a ReAct loop:
#   think -> (maybe) call a tool -> observe result -> think -> ... -> answer
def build_agent():
    return create_agent(
        model=get_model(),
        tools=[get_weather, calculator],
        system_prompt=(
            "You are a helpful assistant. Use your tools when they apply, "
            "and answer concisely."
        ),
    )


# ---------------------------------------------------------------- 3. RUN
def main() -> None:
    header(
        "Agent 0 — the working agent",
        "A healthy trace: one question, two tool calls, one correct answer.",
    )
    agent = build_agent()

    # This question needs BOTH tools, so the trace shows the full loop.
    question = "What's the weather in Izmir right now, and what is 23.5 * 4?"
    show_question(question)

    # Agents speak in chat messages: we send a list of messages in,
    # and get the full conversation (including tool calls) back out.
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})

    # The last message is the model's final answer.
    show_answer(result["messages"][-1].content)
    trace_hint()


if __name__ == "__main__":
    main()
