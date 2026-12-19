"""CLI: one-shot message ya interactive chat.

  python3 -m gravion_ai.agent.cli "yaad rakho kal call hai"
  python3 -m gravion_ai.agent.cli            # interactive
"""
from __future__ import annotations

import sys

from .agent import GravionAgent


def _approve(action: dict) -> bool:
    print(f"approval chahiye: {action}")
    return input("karu? (haa/nahi) ").strip().lower() in ("haa", "ha", "yes", "y")


def main() -> None:
    agent = GravionAgent(approve=_approve)
    print(f"Gravion Agent | backend: {agent.backend.name}")
    if len(sys.argv) > 1:
        print(agent.handle(" ".join(sys.argv[1:])))
        return
    print("Likho, 'exit' par band. Try: yaad rakho ... / kya yaad hai / files dikhao")
    while True:
        try:
            msg = input("tum> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() in ("exit", "quit", "band"):
            break
        if msg:
            print("gravion>", agent.handle(msg))


if __name__ == "__main__":
    main()
