"""The dependency rule, enforced by parsing imports rather than by convention.

    belief/  reasoning/  environment/     three leaves; none of them may import another
    economic_agents/                      may import all three
    driver                                may import economic_agents + environment

The point is that a period can be reasoned about one layer at a time: the planner cannot
quietly start reading the GP, the environment cannot start asking what the agent believes.
Relative imports are resolved before checking, and TYPE_CHECKING blocks count — they are
still edges in the graph a reader has to follow.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "firm_learning_reasoning"
LEAVES = ("belief", "reasoning", "environment")
ALLOWED = {
    "belief": {"belief"},
    "reasoning": {"reasoning"},
    "environment": {"environment"},
    "economic_agents": {"economic_agents", "belief", "reasoning", "environment"},
    "driver": {"economic_agents", "environment"},
}


def module_name(path: Path) -> str:
    """Dotted name of a file under src/, e.g. firm_learning_reasoning.belief.gp."""
    rel = path.relative_to(SRC.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def imported_modules(path: Path) -> set[str]:
    """Every `firm_learning_reasoning.*` module this file imports, relative imports resolved."""
    tree = ast.parse(path.read_text())
    here = module_name(path).split(".")
    package = here if path.name == "__init__.py" else here[:-1]
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative: climb `level - 1` packages from the containing one
                base = package[: len(package) - (node.level - 1)]
                found.add(".".join([*base, node.module]) if node.module else ".".join(base))
            elif node.module:
                found.add(node.module)
    return {m for m in found if m.startswith("firm_learning_reasoning")}


def layer_of(module: str) -> str:
    """Which layer a `firm_learning_reasoning.x[.y]` module belongs to ('' for the loose top level)."""
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else ""


SOURCES = sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts)
LAYERED = [p for p in SOURCES if layer_of(module_name(p)) in ALLOWED]


def test_the_suite_actually_found_the_package():
    assert len(SOURCES) > 10
    assert {layer_of(module_name(p)) for p in LAYERED} == set(ALLOWED)


@pytest.mark.parametrize("path", LAYERED, ids=lambda p: module_name(p))
def test_module_only_imports_its_allowed_layers(path):
    layer = layer_of(module_name(path))
    for imported in imported_modules(path):
        target = layer_of(imported)
        if target == "":  # a loose top-level module like firm.py is nobody's dependency here
            continue
        assert target in ALLOWED[layer], (
            f"{module_name(path)} ({layer}/) imports {imported} ({target}/); "
            f"{layer}/ may only import {sorted(ALLOWED[layer])}"
        )


@pytest.mark.parametrize("leaf", LEAVES)
def test_leaves_do_not_import_each_other(leaf):
    """The headline rule, stated directly rather than inferred from the table above."""
    others = set(LEAVES) - {leaf}
    for path in SRC.glob(f"{leaf}/*.py"):
        assert not {layer_of(m) for m in imported_modules(path)} & others


def test_the_planner_and_the_oracle_are_standalone():
    """`reasoning/` is pure math and a protocol: no first-party imports at all, so a Planner
    can be constructed and driven with three arrays."""
    for name in ("planner.py", "oracle.py"):
        assert imported_modules(SRC / "reasoning" / name) == set()


def test_nothing_depends_on_the_driver():
    """The loop is the top of the graph; no layer may import it back."""
    for path in SOURCES:
        assert "firm_learning_reasoning.driver" not in imported_modules(path)
