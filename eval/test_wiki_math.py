"""wiki_math.clean_math: Wikipedia's MathML spill + `{\\displaystyle ...}` alt text become `$...$` LaTeX."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wiki_math import clean_math, tex_of  # noqa: E402


def spill(tokens, alt):
    """The saved-page shape: blank indented lines, one token per indented line, then the alt text line."""
    return "\n  \n    \n      \n" + "".join(f"        {t}\n" for t in tokens) + "      \n    \n    " + alt + "\n  \n"


FTC = list("F(b)−F(a)=F(c)−F(a)+F(b)−F(c).")


def test_spill_and_alt_text_become_one_inline_formula():
    text = "By additivity," + spill(FTC, r"{\displaystyle F(b)-F(a)=F(c)-F(a)+F(b)-F(c).}") + " The rest follows."
    assert clean_math(text) == "By additivity,$F(b)-F(a)=F(c)-F(a)+F(b)-F(c)$. The rest follows."


def test_inline_math_inside_a_sentence():
    text = "Given a continuous function " + spill(list("y=f(x)"), r"{\displaystyle y=f(x)}") + \
           " whose graph is a curve, and a point " + spill(["x"], r"{\displaystyle x}") + ", we set"
    assert clean_math(text) == "Given a continuous function $y=f(x)$ whose graph is a curve, and a point $x$, we set"


def test_block_formula_keeps_its_own_line_and_punctuation_outside():
    text = "Let F be defined by" + spill(["F", "(", "x", ")", "="], r"{\displaystyle F(x)=\int _{a}^{x}f(t)\,dt.}") + \
           "\nThat is, F is an antiderivative."
    out = clean_math(text)
    assert out.startswith("Let F be defined by\n$$F(x)=\\int _{a}^{x}f(t)\\,dt$$.")
    assert out.rstrip().endswith("That is, F is an antiderivative.")
    assert "\n        F\n" not in out


def test_a_colon_before_the_formula_makes_it_a_block():
    text = "So:" + spill(list("A≈fh"), r"{\displaystyle A\approx fh}") + " where h is small."
    assert clean_math(text).startswith("So:\n$$A\\approx fh$$")


def test_nested_and_escaped_braces_and_inner_style_commands():
    alt = r"{\displaystyle {\frac {1}{2}}\left\{x:{\textstyle \sum _{i}x_{i}}>0\right\},}"
    assert tex_of(alt) == (r"{\frac {1}{2}}\left\{x:{\sum _{i}x_{i}}>0\right\}", ",")
    text = "The set" + spill(["1", "2", "{"], alt) + " is open."
    assert clean_math(text) == r"The set$" + r"{\frac {1}{2}}\left\{x:{\sum _{i}x_{i}}>0\right\}$, is open."


def test_thin_space_before_the_brace_is_not_punctuation():
    assert tex_of(r"{\displaystyle f(t)\,}") == (r"f(t)\,", "")


def test_dollar_wrapped_alt_text_keeps_one_pair_of_delimiters():
    assert clean_math(r"weights is ${\displaystyle a(G)\geq 0.}$ Next") == r"weights is $a(G)\geq 0$. Next"


def test_alt_text_inside_existing_math_loses_only_the_style_command():
    assert clean_math(r"$x + {\displaystyle y}$ and") == r"$x + {y}$ and"


def test_short_lines_elsewhere_are_kept():
    text = "Steps:\n-\na\nb\n\n| x | y |\n|---|---|\n| 1 | 2 |\n\nThen the value " + \
           spill(["v"], r"{\displaystyle v}") + " is set.\n  \n    \n      \n        q\n"
    out = clean_math(text)
    assert out.startswith("Steps:\n-\na\nb\n\n| x | y |\n|---|---|\n| 1 | 2 |\n\nThen the value $v$ is set.")
    assert out.endswith("        q\n")  # an indented run with no alt text after it is not spill


def test_short_run_before_alt_text_is_left_alone():
    text = "Values\n  a\n    {\\displaystyle a}\n\nNext."
    assert clean_math(text) == "Values\n  a\n$$a$$\n\nNext."


def test_text_without_math_is_unchanged():
    text = "Plain text\n\n  indented\n x\n$a+b$ and {braces}\n"
    assert clean_math(text) is text
