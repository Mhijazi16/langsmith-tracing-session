"""Agent 3 — output parsing failure (schema drift).

THE BUG: the prompt asks for priority as "high/medium/low", but the
Pydantic schema expects priority as an INTEGER (1-5). Prompt and schema
drifted apart — a classic bug when two people edit different files.

QA lesson: this one actually crashes. The trace shows the model did its
job (valid JSON, matching the prompt) — the defect is in OUR contract,
not in the model.
"""
from dotenv import load_dotenv; load_dotenv()
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from rich import print


# What the CODE expects: priority is an int from 1 to 5.
class SupportTicket(BaseModel):
    title: str = Field(description="Short ticket title")
    priority: int = Field(description="Priority from 1 (low) to 5 (critical)")


# What the PROMPT asks for: priority is "high" / "medium" / "low".
prompt = """Extract a support ticket from this customer message.
Reply with ONLY a JSON object with keys:
  "title": short summary of the issue
  "priority": one of "high", "medium" or "low"

Customer message: {message}"""

model = ChatOllama(model="gpt-oss:120b", base_url="https://ollama.com")
parser = PydanticOutputParser(pydantic_object=SupportTicket)

message = "Your app deleted my invoice data and I have an audit tomorrow!!"
print(f"\n[bold blue]Customer message:[/] {message}")

raw = model.invoke(prompt.format(message=message))
print(f"\n[dim]Model returned:[/] {raw.content}")

try:
    ticket = parser.parse(raw.content)
    print(f"\n[bold green]Parsed ticket:[/] {ticket}")
except OutputParserException as exc:
    print("\n[bold red]OutputParserException![/]")
    print(f"[red]{str(exc)[:400]}[/]")
    print("\n[yellow]The model followed the PROMPT. The parser followed the SCHEMA.[/]")
    print("[dim]Two sources of truth = schema drift. The trace proves whose bug it is.[/]")
