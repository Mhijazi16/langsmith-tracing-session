"""Shared helpers: model setup, pretty printing, environment checks."""
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

DEFAULT_MODEL = "ollama:gpt-oss:120b"
OLLAMA_CLOUD = "https://ollama.com"

KEY_FOR_PROVIDER = {
    "ollama": "OLLAMA_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


def model_name() -> str:
    return os.environ.get("MODEL", DEFAULT_MODEL)


def check_env() -> None:
    """Fail fast with a clear message instead of a confusing stack trace."""
    provider = model_name().split(":", 1)[0]
    key = KEY_FOR_PROVIDER.get(provider)
    if key and not os.environ.get(key):
        console.print(
            f"[bold red]{key} is not set.[/] "
            "Copy .env.example to .env and add your key."
        )
        raise SystemExit(1)
    if os.environ.get("LANGSMITH_TRACING", "").lower() != "true":
        console.print(
            "[yellow]Warning: LANGSMITH_TRACING is not 'true' — "
            "this run will NOT appear in LangSmith.[/]"
        )


def get_model():
    check_env()
    name = model_name()
    if name.startswith("ollama:"):
        # Point at Ollama Cloud; the ollama client reads OLLAMA_API_KEY itself.
        base_url = os.environ.get("OLLAMA_HOST", OLLAMA_CLOUD)
        return init_chat_model(name, base_url=base_url)
    return init_chat_model(name)


def header(title: str, lesson: str) -> None:
    console.print(Panel(f"[bold]{title}[/]\n[dim]{lesson}[/]", border_style="cyan"))


def show_question(question: str) -> None:
    console.print(f"\n[bold blue]Question:[/] {question}")


def show_answer(text: str) -> None:
    console.print(Panel(str(text), title="Final answer", border_style="green"))


def trace_hint() -> None:
    project = os.environ.get("LANGSMITH_PROJECT", "default")
    console.print(
        f"[dim]Trace: https://smith.langchain.com → project [bold]{project}[/bold][/]\n"
    )
