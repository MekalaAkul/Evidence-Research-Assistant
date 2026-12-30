"""Prompts live in .txt files next to this module, so they can be read, diffed and edited
without touching Python. Placeholders use $name (string.Template) so JSON braces are safe."""
import re
from pathlib import Path
from string import Template

_DIR = Path(__file__).parent
# "<" that begins one of OUR delimiters (open or close, any case, spaces allowed, "</question" without ">" too)
_DELIMITER = re.compile(r"<(?=\s*/?\s*(?:question|findings|untrusted|evidence|claims?|sentence)\b)", re.IGNORECASE)


def load_prompt(name: str, /, **variables: str) -> str:
    text = (_DIR / f"{name}.txt").read_text(encoding="utf-8")
    return Template(text).substitute(**variables)  # raises KeyError if a variable is missing


def neutralise(text: str) -> str:
    """Untrusted text with every copy of one of our delimiter tags made harmless (its '<' becomes '&lt;')."""
    return _DELIMITER.sub("&lt;", text)


def wrap_untrusted(tag: str, text: str) -> str:
    """Put untrusted text inside <tag>, neutralising any copy of our delimiters so it cannot close the block early.
    Only our own tag names are touched, so ordinary text such as 'p < 0.05' is unchanged."""
    return f"<{tag}>\n{neutralise(text)}\n</{tag}>"
