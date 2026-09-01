"""
Deterministic notation renderers off the canonical EER IR.

Supported notations:
  - chen   : Chen notation via graph.py (PNG)
  - dot    : Graphviz DOT (Chen-style)
  - crows  : Crow's Foot ER notation as Graphviz DOT
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .ir import BinaryRelationship, EERGraph, ISARelationship
from .ir_adapter import to_conceptual_json


def _card_to_crows(card: str) -> str:
    """Map cardinality token to Crow's Foot edge suffix notation."""
    c = (card or "").upper()
    if c in ("N", "M", "*", "MANY"):
        return "0..*"
    if c in ("1", "ONE"):
        return "1"
    return "?"


def render_crows_foot_dot(graph: EERGraph, title: str = "") -> str:
    """
    Render canonical IR as Crow's Foot notation Graphviz DOT.

    Entities are rectangles; relationships are diamond nodes; ISA uses triangle
    nodes.  Edge labels carry Crow's Foot cardinality (1, 0..*, etc.).
    """
    lines = [
        "digraph EER {",
        '  graph [rankdir=LR, fontsize=12, labelloc=t];',
        '  node  [fontname="Helvetica"];',
        '  edge  [fontname="Helvetica"];',
    ]
    if title:
        lines.append(f'  label="{title}";')

    for name, ent in graph.entities.items():
        attrs = "\\n".join(a.name for a in ent.attributes[:8])
        label = f"{name}\\n{attrs}" if attrs else name
        style = "dashed" if ent.weak else "solid"
        pk = f' PK: {",".join(ent.primary_keys)}' if ent.primary_keys else ""
        lines.append(
            f'  "{name}" [shape=record, label="{{{label}{pk}}}", style={style}];'
        )

    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            rid = f"rel_{rel.name}"
            lines.append(f'  "{rid}" [shape=diamond, label="{rel.name}"];')
            for i, ent in enumerate(rel.entities):
                card = _card_to_crows(rel.cardinality[i]) if i < len(rel.cardinality) else "?"
                lines.append(f'  "{ent}" -> "{rid}" [label="{card}"];')

        elif isinstance(rel, ISARelationship):
            isa_id = f"isa_{rel.superclass}_{'_'.join(rel.subclasses)}"
            lines.append(f'  "{isa_id}" [shape=triangle, label="ISA"];')
            for sub in rel.subclasses:
                lines.append(f'  "{sub}" -> "{isa_id}";')
            lines.append(f'  "{isa_id}" -> "{rel.superclass}";')

    lines.append("}")
    return "\n".join(lines)


def render_chen_dot(graph: EERGraph, title: str = "") -> str:
    """Render canonical IR as Chen-style Graphviz DOT."""
    lines = [
        "digraph ChenEER {",
        '  graph [overlap=false, fontsize=12];',
        '  node  [fontname="Helvetica"];',
    ]
    if title:
        lines.append(f'  label="{title}";')

    for name, ent in graph.entities.items():
        style = "dashed" if ent.weak else "solid"
        lines.append(f'  "{name}" [shape=rectangle, label="{name}", style={style}];')
        for a in ent.attributes:
            aid = f"{name}_{a.name}"
            shape = "ellipse"
            if a.role == "derived":
                shape = "ellipse, style=dashed"
            elif a.role == "multivalued":
                shape = "doublecircle"
            lines.append(f'  "{aid}" [shape={shape}, label="{a.name}"];')
            lines.append(f'  "{aid}" -> "{name}" [dir=none];')

    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            rid = f"rel_{rel.name}"
            lines.append(f'  "{rid}" [shape=diamond, label="{rel.name}"];')
            for i, ent in enumerate(rel.entities):
                lbl = rel.cardinality[i] if i < len(rel.cardinality) else ""
                lines.append(f'  "{ent}" -> "{rid}" [label="{lbl}", dir=none];')
        elif isinstance(rel, ISARelationship):
            iid = f"isa_{rel.superclass}"
            lines.append(f'  "{iid}" [shape=triangle, label="{rel.rel_name}"];')
            for sub in rel.subclasses:
                lines.append(f'  "{sub}" -> "{iid}" [dir=none];')
            lines.append(f'  "{iid}" -> "{rel.superclass}" [dir=none];')

    lines.append("}")
    return "\n".join(lines)


def render_chen_png(
    graph: EERGraph,
    output_path: str,
    title: str = "",
) -> str:
    """
    Render Chen notation PNG using the existing graph.py engine.

    Returns the output file path.
    """
    import sys

    codes_dir = Path(__file__).resolve().parents[1]
    if str(codes_dir) not in sys.path:
        sys.path.insert(0, str(codes_dir))

    from graph import create_diagram

    conceptual = to_conceptual_json(graph)
    # graphviz render() appends .png — pass stem without extension
    stem = str(Path(output_path).with_suffix(""))
    create_diagram(
        context=None,
        entities=conceptual["entities"],
        relationships=conceptual["relationships"],
        output_path=stem,
        stage_name=title,
    )
    return f"{stem}.png"


def render_to_file(
    graph: EERGraph,
    output_path: str,
    notation: str = "chen",
    title: str = "",
) -> str:
    """
    Render graph to file in the requested notation.

    Parameters
    ----------
    notation : str
        ``chen`` (PNG via graph.py), ``dot`` (Chen DOT), ``crows`` (Crow's Foot DOT).
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if notation == "chen":
        png_path = str(path.with_suffix(".png"))
        return render_chen_png(graph, png_path, title=title)

    if notation == "crows":
        dot = render_crows_foot_dot(graph, title=title)
    else:
        dot = render_chen_dot(graph, title=title)

    dot_path = str(path.with_suffix(".dot"))
    with open(dot_path, "w", encoding="utf-8") as f:
        f.write(dot)

    # Attempt PNG compilation if graphviz is available
    try:
        from graphviz import Source

        png_path = str(path.with_suffix(".png"))
        Source(dot).render(filename=str(path.with_suffix("")), format="png", cleanup=True)
        return png_path
    except Exception:
        return dot_path
