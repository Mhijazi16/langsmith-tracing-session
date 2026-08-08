from rich.console import Console

console = Console()


def chat(agent, messages=None):
    messages = list(messages) if messages else []
    console.print("\n[dim]Chat with the agent — type 'q' to quit.[/]")
    while True:
        try:
            question = console.input("\n[bold blue]You:[/] ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue
        result = agent.invoke(
            {"messages": messages + [{"role": "user", "content": question}]}
        )
        messages = result["messages"]
        console.print(f"\n[bold green]Agent:[/] {messages[-1].content}")
