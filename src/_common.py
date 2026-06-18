# Shared helpers for the 5 experiment notebooks.
# - Extracts the foundation cells (1-11) and the standard train/decode cells
#   (12-17) from ../build_notebook.py WITHOUT executing it (AST parse), so every
#   experiment notebook stays byte-identical to the main pipeline where it is not
#   the experimental variable.
# - write_notebook() emits a Kaggle-runnable .ipynb with the same schema the main
#   builder uses; compile_check() ast-parses every cell body so a generated
#   notebook can never ship a syntax error.
import ast, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_BUILDER = ROOT / "build_notebook.py"


def _extract_cells():
    # collect the string argument of every top-level `add(...)` call, in source order
    tree = ast.parse(BASE_BUILDER.read_text(encoding="utf-8"))
    out = []
    for stmt in tree.body:
        if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                and getattr(stmt.value.func, "id", None) == "add"):
            arg = stmt.value.args[0]
            assert isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            out.append(arg.value)
    return out


ALL = _extract_cells()                 # ALL[0]=cell1 ... ALL[16]=cell17
assert len(ALL) == 17, f"expected 17 base cells, got {len(ALL)}"

FOUNDATION = ALL[:11]                   # cells 1-11  (env..decode/eval)
CELL = {i + 1: ALL[i] for i in range(len(ALL))}   # CELL[9] == cell 9 source


def replace_in(src, old, new):
    assert old in src, f"anchor not found:\n{old[:120]}..."
    return src.replace(old, new)


def compile_check(cells):
    for i, c in enumerate(cells, 1):
        try:
            ast.parse(c)
        except SyntaxError as e:
            raise SyntaxError(f"cell {i} failed to parse: {e}") from e
    return True


def write_notebook(cells, path):
    compile_check(cells)
    nb = {
        "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": c.strip("\n").splitlines(keepends=True)}
                  for c in cells],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    path = Path(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"wrote {path.name} with {len(cells)} cells")
