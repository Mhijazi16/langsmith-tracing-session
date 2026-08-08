from dotenv import load_dotenv

load_dotenv()
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from rich import print


class SupportTicket(BaseModel):
    title: str = Field(description="Short ticket title")
    priority: int = Field(description="Priority from 1 (low) to 5 (critical)")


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
