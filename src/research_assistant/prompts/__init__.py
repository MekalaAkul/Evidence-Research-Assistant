"""Prompts live in .txt files next to this module, so they can be read, diffed and edited
without touching Python. Placeholders use $name (string.Template) so JSON braces are safe."""
from pathlib import Path
from string import Template

_DIR = Path(__file__).parent


def load_prompt(name: str, /, **variables: str) -> str:
    text = (_DIR / f"{name}.txt").read_text(encoding="utf-8")
    return Template(text).substitute(**variables)  # raises KeyError if a variable is missing
