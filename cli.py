import os
import runpy

import typer
from dotenv import load_dotenv
from rich import print
from rich.table import Table

load_dotenv()
app = typer.Typer(add_completion=False)

DEMOS = {
    "0": (
        "agent_0_working",
        "The working agent",
        "How an agent is built; a healthy trace",
    ),
    "1": (
        "agent_1_wrong_tool",
        "Wrong tool choice",
        "Swapped descriptions -> wrong tool called",
    ),
    "2": (
        "agent_2_hallucination",
        "Hallucination",
        "Empty KB result -> confident made-up answer",
    ),
    "3": (
        "agent_3_parse_failure",
        "Parsing failure",
        "Prompt/schema drift -> OutputParserException",
    ),
    "4": (
        "agent_4_loop",
        "Infinite loop",
        "Runaway agent stopped by the recursion limit",
    ),
    "5": (
        "agent_5_slow",
        "Latency issue",
        "One slow tool -> find the 8s span in the trace waterfall",
    ),
    "evals": (
        "run_evals",
        "Run the evals",
        "Score the weather agent against a LangSmith dataset",
    ),
}


def menu() -> None:
    table = Table(
        title="IZTech Valley Company Agent — evals & tracing demos",
        border_style="cyan",
    )
    table.add_column("id", style="bold")
    table.add_column("demo", style="bold green")
    table.add_column("what it shows", style="dim")
    for key, (_, name, desc) in DEMOS.items():
        table.add_row(key, name, desc)
    print(table)
    print("[dim]Run one with:[/] python cli.py run [bold]<id>[/]")


@app.command()
def run(demo: str) -> None:
    """Run a demo by id (0-4 or 'evals')."""
    if demo not in DEMOS:
        print(f"[red]Unknown demo '{demo}'.[/]")
        menu()
        raise typer.Exit(1)
    if not os.getenv("OLLAMA_API_KEY"):
        print(
            "[bold red]OLLAMA_API_KEY is not set.[/] Copy .env.example to .env and fill it in."
        )
        raise typer.Exit(1)
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        print(
            "[yellow]Warning: LANGSMITH_TRACING != 'true' — this run will NOT be traced.[/]"
        )
    runpy.run_module(DEMOS[demo][0], run_name="__main__")


@app.callback(invoke_without_command=True)
def default(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        menu()


if __name__ == "__main__":
    app()
