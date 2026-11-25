"""Wikipedia math in saved pages -> `$...$` LaTeX.

Pages saved from Wikipedia's rendered HTML hold each formula twice: first the MathML presentation text, spilled
one token per indented line, then the TeX alt text `{\\displaystyle ...}` on its own line. clean_math() keeps the
TeX as `$X$` (inline, when the sentence goes on after it) or `$$X$$` (a formula of its own), drops the spill
run just before it, moves a trailing `.`/`,`/`;`/`:` outside the math and removes \\displaystyle / \\textstyle.
Pages saved as `${\\displaystyle X}$` lose the wrapper only. Stdlib only: build_knowledge.py applies it to text
sources before chunking, and a page fetcher can use tex_of() when it saves new pages.
"""
from __future__ import annotations

import re

OPEN_RE = re.compile(r"\{\\(?:display|text)style(?![A-Za-z])")
STYLE_RE = re.compile(r"\\(?:display|text)style(?![A-Za-z])\s*")
# MathML spill: blank lines and indented short token lines. Real text lines around a formula start with at most
# one space (" and ", ", then"), so the indentation is what tells them apart.
SPILL_RE = re.compile(r"[ \t]*|[ \t]{4,}\S.{0,38}")
MIN_SPILL = 3  # lines; a shorter run before the alt text is left alone
# after the alt text: its line end, whitespace-only (not empty) lines, then a line that carries on the sentence
# (" whose graph...", ", then"); an empty line in between is a paragraph break, so the formula stands alone
CONT_RE = re.compile(r"[ \t]*\n(?:[ \t]+\n)*(?= +\S|[,.;:)\]])")
PUNCT_RE = re.compile(r"(?<!\\)\s*([.,;:])$")


def closing(text: str, i: int) -> int:
    """Index just past the brace that closes the `{` at text[i], or -1. Escaped braces (\\{ \\}) don't count."""
    depth, j = 0, i
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return -1


def tex_of(alt: str) -> tuple[str, str]:
    """(TeX, trailing punctuation) from alt text such as `{\\displaystyle F(x)=f(x).}`."""
    alt = alt.strip()
    if alt.startswith("{") and closing(alt, 0) == len(alt):
        alt = alt[1:-1]
    body = " ".join(STYLE_RE.sub("", alt).split())
    m = PUNCT_RE.search(body)
    return (body[:m.start()], m.group(1)) if m else (body, "")


def clean_math(text: str) -> str:
    if not OPEN_RE.search(text):
        return text
    out, pos = [], 0
    for m in OPEN_RE.finditer(text):
        if m.start() < pos:
            continue  # nested inside an alt text already handled
        end = closing(text, m.start())
        if end < 0:
            continue
        body, punct = tex_of(text[m.start():end])
        before = text[pos:m.start()]
        head = before[before.rfind("\n") + 1:]
        if head.endswith("$") and text.startswith("$", end):  # `${\displaystyle X}$`: keep the page's delimiters
            d = "$$" if head.endswith("$$") and text.startswith("$$", end) else "$"
            out += [before[:-len(d)], f"{d}{body}{d}{punct}"]
            pos = end + len(d)
        elif head.count("$") % 2:  # inside someone else's $...$: drop only the style command
            out += [before, "{", STYLE_RE.sub("", text[m.end():end - 1]).strip(), "}"]
            pos = end
        elif head.strip():  # alt text in the middle of a line
            out += [before, f"${body}${punct}"]
            pos = end
        else:
            lines = before.split("\n")
            k = len(lines) - 1  # lines[-1] is the indentation in front of the alt text
            while k > 1 and SPILL_RE.fullmatch(lines[k - 1]):
                k -= 1
            kept = "\n".join(lines[:k] if len(lines) - 1 - k >= MIN_SPILL else lines[:-1])
            cont = CONT_RE.match(text, end)
            if cont and not kept.rstrip().endswith(":"):
                out += [kept, f"${body}${punct}"]
                pos = cont.end()
            else:
                out += [kept, "\n" if kept else "", f"$${body}$${punct}"]
                pos = end
    out.append(text[pos:])
    return "".join(out)
