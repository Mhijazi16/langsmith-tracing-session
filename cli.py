"""Friendly CLI for the session. Run `python cli.py` to see the menu."""
import importlib

import typer
from rich.table import Table

from common import console

app = typer.Typer(add_completion=False, no_args_is_help=False)

DEMOS = {
    "0": ("agent_0_working", "The working agent", "How an agent is built; a healthy trace"),
    "1": ("agent_1_wrong_tool", "Wrong tool choice", "Swapped descriptions -> wrong tool called"),
    "2": ("agent_2_hallucination", "Hallucination", "Empty KB result -> confident made-up answer"),
    "3": ("agent_3_parse_failure", "Parsing failure", "Prompt/schema drift -> OutputParserException"),
    "4": ("agent_4_loop", "Infinite loop", "Runaway agent stopped by the recursion limit"),
    "evals": ("run_evals", "Run the evals", "Score Agent 0 against a LangSmith dataset"),
}

ALIASES = {
    "working": "0", "wrong-tool": "1", "hallucination": "2",
    "parse": "3", "loop": "4", "eval": "evals",
}


def menu() -> None:
    table = Table(title="AI Agents: Evals & Tracing — demo menu", border_style="cyan")
    table.add_column("id", style="bold")
    table.add_column("demo", style="bold green")
    table.add_column("what it shows", style="dim")
    for key, (_, name, desc) in DEMOS.items():
        table.add_row(key, name, desc)
    console.print(table)
    console.print("[dim]Run one with:[/] python cli.py run [bold]<id>[/]")


@app.command("list")
def list_cmd() -> None:
    """Show the demo menu."""
    menu()


@app.command()
def run(demo: str) -> None:
    """Run a demo by id (0-4 or 'evals')."""
    key = ALIASES.get(demo, demo)
    if key not in DEMOS:
        console.print(f"[red]Unknown demo '{demo}'.[/]")
        menu()
        raise typer.Exit(1)
    module_name = DEMOS[key][0]
    importlib.import_module(module_name).main()


@app.callback(invoke_without_command=True)
def default(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        menu()


if __name__ == "__main__":
    app()
