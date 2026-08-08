"""Agent 3 — output parsing failure (schema drift).

THE BUG: the prompt asks for priority as "high/medium/low", but the
Pydantic schema the parser validates against expects priority as an
INTEGER (1-5). Prompt and schema drifted apart — a classic bug when two
people edit different files.

QA lesson: this one actually crashes. The trace shows the model did its
job (valid JSON, matching the prompt) — the defect is in OUR contract,
not in the model. Stack traces lie; traces don't.
"""
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

from common import console, get_model, header, show_answer, show_question, trace_hint


class SupportTicket(BaseModel):
    title: str = Field(description="Short ticket title")
    priority: int = Field(description="Priority from 1 (low) to 5 (critical)")


PROMPT = """Extract a support ticket from this customer message.
Reply with ONLY a JSON object with keys:
  "title": short summary of the issue
  "priority": one of "high", "medium" or "low"

Customer message: {message}"""


def main() -> None:
    header(
        "Agent 3 — parsing failure",
        "Prompt says priority='high/low', schema says priority=int. Boom.",
    )
    model = get_model()
    parser = PydanticOutputParser(pydantic_object=SupportTicket)

    message = "Your app deleted my invoice data and I have an audit tomorrow!!"
    show_question(message)

    raw = model.invoke(PROMPT.format(message=message))
    console.print(f"[dim]Model returned:[/] {raw.content}")

    try:
        ticket = parser.parse(raw.content)
        show_answer(f"Parsed ticket: {ticket}")
    except OutputParserException as exc:
        console.print("\n[bold red]OutputParserException![/]")
        console.print(f"[red]{str(exc)[:400]}[/]")
        print("  -> The model followed the PROMPT. The parser followed the SCHEMA.")
        print("     Two sources of truth = schema drift. The trace proves whose bug it is.")
    trace_hint()


if __name__ == "__main__":
    main()
