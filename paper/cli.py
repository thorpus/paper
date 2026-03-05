"""Paper CLI — scan, file, and recall your documents."""

import os
import sys
from pathlib import Path

import anthropic
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from rich.prompt import Prompt
from rich.markdown import Markdown

from .db import init_db, save_document, get_all, get_by_id, delete_document, DB_PATH
from .processor import process_document
from .query import answer_query


console = Console()


def get_client() -> anthropic.Anthropic:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        console.print(
            "[bold red]Error:[/] ANTHROPIC_API_KEY environment variable not set.\n"
            "Get your key at https://console.anthropic.com"
        )
        sys.exit(1)
    return anthropic.Anthropic(api_key=key)


# ── Commands ─────────────────────────────────────────────────────────────────

def cmd_add(args: list[str]) -> None:
    """Add one or more documents to the library."""
    if not args:
        console.print("[bold red]Usage:[/] paper add <file> [file2 ...]")
        return

    client = get_client()
    conn = init_db()

    for filepath in args:
        path = Path(filepath)
        console.print(f"\n[bold cyan]Processing:[/] {path.name}")
        with console.status("[bold green]Scanning with Claude...[/]"):
            try:
                doc = process_document(client, path)
            except FileNotFoundError as e:
                console.print(f"  [red]✗ {e}[/]")
                continue
            except Exception as e:
                console.print(f"  [red]✗ Failed to process {path.name}: {e}[/]")
                continue

        doc_id = save_document(conn, doc)

        # Pretty output
        panel_content = (
            f"[bold]Category:[/] {doc.category} › {doc.subcategory}\n"
            f"[bold]Vendor:[/]   {doc.vendor or '—'}\n"
            f"[bold]Date:[/]     {doc.date or '—'}\n"
            f"[bold]Tags:[/]     {', '.join(doc.tags) if doc.tags else '—'}\n\n"
            f"[italic]{doc.summary}[/]"
        )
        if doc.metadata:
            extras = "  ".join(f"{k}: {v}" for k, v in doc.metadata.items())
            panel_content += f"\n[dim]{extras}[/]"

        console.print(
            Panel(
                panel_content,
                title=f"[bold green]✓ Filed as #{doc_id}[/]",
                border_style="green",
            )
        )

    conn.close()


def cmd_ask(args: list[str]) -> None:
    """Ask a natural language question about your documents."""
    if args:
        question = " ".join(args)
    else:
        question = Prompt.ask("\n[bold cyan]What do you want to know?[/]")

    client = get_client()
    conn = init_db()

    with console.status("[bold green]Searching your library...[/]"):
        answer = answer_query(client, question, conn)

    conn.close()

    console.print()
    console.print(Panel(Markdown(answer), title="[bold]Paper[/]", border_style="cyan"))


def cmd_list(args: list[str]) -> None:
    """List documents in the library."""
    conn = init_db()
    docs = get_all(conn, limit=50)
    conn.close()

    if not docs:
        console.print("[dim]No documents yet. Add some with:[/] paper add <file>")
        return

    # Optional category filter
    filter_cat = args[0].lower() if args else None
    if filter_cat:
        docs = [d for d in docs if filter_cat in d["category"].lower() or filter_cat in d["subcategory"].lower()]

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold cyan")
    table.add_column("#", style="dim", width=4)
    table.add_column("Category", width=12)
    table.add_column("Date", width=12)
    table.add_column("Vendor", width=22)
    table.add_column("Summary")

    for doc in docs:
        table.add_row(
            str(doc["id"]),
            f"{doc['category']}\n[dim]{doc['subcategory']}[/]",
            doc["date"] or "—",
            doc["vendor"] or "—",
            doc["summary"],
        )

    console.print(f"\n[bold]{len(docs)} document(s)[/] in your Paper library:\n")
    console.print(table)


def cmd_show(args: list[str]) -> None:
    """Show full detail for a document by ID."""
    if not args or not args[0].isdigit():
        console.print("[bold red]Usage:[/] paper show <id>")
        return

    conn = init_db()
    doc = get_by_id(conn, int(args[0]))
    conn.close()

    if not doc:
        console.print(f"[red]No document found with id {args[0]}[/]")
        return

    content = (
        f"[bold]ID:[/]          {doc['id']}\n"
        f"[bold]File:[/]        {doc['filename']}\n"
        f"[bold]Category:[/]    {doc['category']} › {doc['subcategory']}\n"
        f"[bold]Date:[/]        {doc['date'] or '—'}\n"
        f"[bold]Vendor:[/]      {doc['vendor'] or '—'}\n"
        f"[bold]Tags:[/]        {', '.join(doc['tags']) if doc['tags'] else '—'}\n"
        f"[bold]Filed:[/]       {doc['created_at'][:10]}\n"
    )
    if doc["metadata"]:
        content += "\n[bold]Details:[/]\n"
        for k, v in doc["metadata"].items():
            content += f"  {k}: {v}\n"

    content += f"\n[bold]Summary:[/]\n  {doc['summary']}\n"
    content += f"\n[bold]Full text:[/]\n[dim]{doc['raw_text']}[/]"

    console.print(
        Panel(content, title=f"[bold]Document #{doc['id']}[/]", border_style="cyan")
    )


def cmd_delete(args: list[str]) -> None:
    """Remove a document from the library."""
    if not args or not args[0].isdigit():
        console.print("[bold red]Usage:[/] paper delete <id>")
        return

    conn = init_db()
    doc = get_by_id(conn, int(args[0]))
    if not doc:
        console.print(f"[red]No document found with id {args[0]}[/]")
        conn.close()
        return

    console.print(f"Delete [bold]{doc['summary']}[/]? (y/N) ", end="")
    confirm = input().strip().lower()
    if confirm == "y":
        delete_document(conn, int(args[0]))
        console.print("[green]Deleted.[/]")
    else:
        console.print("[dim]Cancelled.[/]")
    conn.close()


def cmd_chat(_args: list[str]) -> None:
    """Interactive chat mode — ask multiple questions in a row."""
    client = get_client()
    conn = init_db()

    console.print(
        Panel(
            "[bold]Paper Chat[/] — ask anything about your documents.\n"
            "Type [bold cyan]exit[/] or [bold cyan]quit[/] to stop.",
            border_style="cyan",
        )
    )

    while True:
        try:
            question = Prompt.ask("\n[bold cyan]You[/]")
        except (KeyboardInterrupt, EOFError):
            break

        if question.strip().lower() in ("exit", "quit", "q"):
            break

        if not question.strip():
            continue

        with console.status("[bold green]Thinking...[/]"):
            answer = answer_query(client, question, conn)

        console.print()
        console.print(Panel(Markdown(answer), title="[bold]Paper[/]", border_style="green"))

    conn.close()
    console.print("\n[dim]Goodbye.[/]")


def cmd_info(_args: list[str]) -> None:
    """Show library stats."""
    conn = init_db()
    docs = get_all(conn, limit=10000)
    conn.close()

    if not docs:
        console.print("[dim]Library is empty.[/]")
        return

    from collections import Counter
    cats = Counter(d["category"] for d in docs)

    table = Table(box=box.SIMPLE, show_header=False)
    table.add_column("Category", style="cyan")
    table.add_column("Count", justify="right")
    for cat, count in sorted(cats.items()):
        table.add_row(cat, str(count))

    console.print(
        Panel(
            f"[bold]{len(docs)} total documents[/]\n"
            f"[dim]Storage:[/] {DB_PATH.parent}\n",
            title="[bold]Paper Library[/]",
            border_style="cyan",
        )
    )
    console.print(table)


# ── Entry point ───────────────────────────────────────────────────────────────

COMMANDS = {
    "add":    (cmd_add,    "Scan and file a document:   paper add receipt.jpg"),
    "ask":    (cmd_ask,    "Ask a question:             paper ask when did I get new tires"),
    "list":   (cmd_list,   "List documents:             paper list [category]"),
    "show":   (cmd_show,   "Show document detail:       paper show <id>"),
    "delete": (cmd_delete, "Remove a document:          paper delete <id>"),
    "chat":   (cmd_chat,   "Interactive Q&A mode:       paper chat"),
    "info":   (cmd_info,   "Library stats:              paper info"),
}

HELP = """[bold cyan]Paper[/] — your AI-powered document organizer

[bold]Commands:[/]
""" + "\n".join(f"  [cyan]{cmd:<8}[/]  {desc}" for cmd, (_, desc) in COMMANDS.items())


def main() -> None:
    args = sys.argv[1:]

    if not args or args[0] in ("-h", "--help", "help"):
        console.print(Panel(HELP, border_style="cyan", padding=(1, 2)))
        return

    cmd = args[0].lower()
    if cmd not in COMMANDS:
        console.print(f"[red]Unknown command:[/] {cmd}")
        console.print(f"Run [cyan]paper help[/] to see available commands.")
        sys.exit(1)

    fn, _ = COMMANDS[cmd]
    fn(args[1:])
