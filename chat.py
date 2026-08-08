from rich.console import Console

console = Console()


def chat(agent, config=None):
    messages = []
    console.print("\n[dim]Ask the agent anything — type 'q' to quit.[/]")
    while True:
        try:
            question = console.input("\n[bold blue]You:[/] ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue
        try:
            result = agent.invoke(
                {"messages": messages + [{"role": "user", "content": question}]},
                config=config or {},
            )
        except Exception as exc:
            console.print(f"\n[bold red]{type(exc).__name__}:[/] {str(exc)[:300]}")
            continue
        messages = result["messages"]
        console.print(f"\n[bold green]Agent:[/] {messages[-1].content}")
