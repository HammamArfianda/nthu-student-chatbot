"""Ask the bot questions in your terminal.

Run:  python -m chatbot.chat                     (interactive)
      python -m chatbot.chat "How do I renew my ARC?"   (one question)
      add --show-passages to see what the search found
"""

import argparse

from . import config
from .rag import answer, format_sources


def main() -> None:
    parser = argparse.ArgumentParser(description="NTHU international student chatbot (terminal version)")
    parser.add_argument("question", nargs="*", help="a question; leave empty for interactive mode")
    parser.add_argument("--show-passages", action="store_true", help="print the retrieved passages and scores")
    args = parser.parse_args()

    from .store import VectorStore

    store = VectorStore()
    if store.count() == 0:
        print("The index is empty. Run `python -m chatbot.fetch` and `python -m chatbot.ingest` first.")
        return
    print(f"Using {config.LLM_PROVIDER} with {store.count()} chunks. Type 'quit' to exit.\n")

    def ask(q: str) -> None:
        ans = answer(q, store)
        if args.show_passages:
            for i, r in enumerate(ans.sources, 1):
                print(f"[{i}] score {r.score:.2f} - {r.source}\n    {r.text[:200]}...\n")
        print(ans.text)
        if ans.sources:
            print("\nRead more:\n" + format_sources(ans))
        print()

    if args.question:
        ask(" ".join(args.question))
        return
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit"}:
            break
        if q:
            ask(q)


if __name__ == "__main__":
    main()
