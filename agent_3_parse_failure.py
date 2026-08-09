import warnings

from dotenv import load_dotenv

warnings.filterwarnings("ignore", message="Core Pydantic V1")
load_dotenv()
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from rich.console import Console

console = Console()


class SupportTicket(BaseModel):
    title: str = Field(description="Short ticket title")
    priority: int = Field(description="Priority from 1 (low) to 5 (critical)")


prompt = """Extract a support ticket from this IZTech Valley helpdesk message.
Reply with ONLY a JSON object with keys:
  "title": short summary of the issue
  "priority": one of "high", "medium" or "low"

Customer message: {message}"""

model = ChatOllama(model="gpt-oss:20b", base_url="https://ollama.com")
# model = ChatOllama(model="llama3.2")  # local Ollama, run: ollama pull llama3.2
parser = PydanticOutputParser(pydantic_object=SupportTicket)

console.print("[bold cyan]Agent 3 — parse failure[/] · no tools, model + strict Pydantic parser · prompt/schema drift crashes it")
console.print("[dim]Type a customer complaint to turn into a ticket — 'q' to quit.[/]")
console.print(
    "[dim]Try: Your ValleyCloud server deleted my invoice data and I have an audit tomorrow!![/]"
)
while True:
    try:
        message = console.input("\n[bold blue]Customer:[/] ").strip()
    except (KeyboardInterrupt, EOFError):
        break
    if message.lower() in ("q", "quit", "exit"):
        break
    if not message:
        continue
    raw = model.invoke(prompt.format(message=message))
    console.print(f"\n[dim]Model returned:[/] {raw.content}")
    try:
        console.print(f"\n[bold green]Parsed ticket:[/] {parser.parse(raw.content)}")
    except OutputParserException as exc:
        console.print(
            f"\n[bold red]OutputParserException![/]\n[red]{str(exc)[:300]}[/]"
        )
        console.print(
            "[yellow]The model followed the PROMPT. The parser followed the SCHEMA.[/]"
        )
