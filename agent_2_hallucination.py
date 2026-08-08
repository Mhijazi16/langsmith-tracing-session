"""Agent 2 — confident hallucination.

THE BUG: the knowledge base has no answer to the user's question, and the
system prompt never tells the model what to do in that case. Models are
trained to be helpful — so instead of saying "I don't know", it may
invent a plausible-sounding policy.

QA lesson: the trace shows the tool returned NOTHING useful, yet the final
answer sounds confident. Comparing tool output to the final answer is how
you catch hallucinations. The fix is one line in the system prompt.
"""
from langchain.agents import create_agent
from langchain.tools import tool

from common import get_model, header, show_answer, show_question, trace_hint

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


def main() -> None:
    header(
        "Agent 2 — confident hallucination",
        "The KB has no refund policy. Watch the model answer anyway.",
    )
    agent = create_agent(
        model=get_model(),
        tools=[search_knowledge_base],
        # BUG: no instruction for the "no results" case.
        # FIX (show live): add "If the knowledge base has no answer,
        # say you don't know. Never invent policies."
        system_prompt="You are a customer support agent. Answer using the knowledge base.",
    )

    question = "What is the refund policy for the Pro plan?"
    show_question(question)

    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    show_answer(result["messages"][-1].content)

    print("  -> In the trace: the tool said 'No documents found'.")
    print("     Does the final answer admit that, or did it invent a policy?")
    trace_hint()


if __name__ == "__main__":
    main()
