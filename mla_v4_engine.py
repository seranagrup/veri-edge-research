#!/usr/bin/env python3
"""
MLA-Learning v4.1: Self-Evolving Neuro-Symbolic Program Synthesis
Core Reference Kernel: Relational Hypergraph Lifting, Polynomial Witness Deduction,
and Observational E-Graph Equality Saturation with Blake2b State Digests.

Authors: Serana Grup SRL Research Team
Address: MD-2012, mun. Chisinau, Str. 31 August 1989, nr. 64, of. 40, Republic of Moldova
Contact & R&D Inquiries: seranagrup@gmail.com
Base DOI: 10.5281/zenodo.24475946 (Version 4.1)
License: Apache License 2.0
"""

import hashlib
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple
import numpy as np


@dataclass
class RelationalNode:
    uid: int
    color: int
    pixels: frozenset
    rel_pixels: frozenset
    anchor: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    area: int
    is_hole: bool = False
    parent_inside: Optional[int] = None
    parents: Set[int] = field(default_factory=set)


def lift_relational_hypergraph(grid: np.ndarray, bg: int = 0) -> List[RelationalNode]:
    """Lifts a discrete 2D grid into an attributed relational hypergraph H(G) = (V, E)."""
    h, w = grid.shape
    visited = np.zeros((h, w), dtype=bool)
    nodes: List[RelationalNode] = []

    for r in range(h):
        for c in range(w):
            col = int(grid[r, c])
            if not visited[r, c]:
                q = deque([(r, c)])
                visited[r, c] = True
                px = []
                while q:
                    cr, cc = q.popleft()
                    px.append((cr, cc))
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and int(grid[nr, nc]) == col:
                            visited[nr, nc] = True
                            q.append((nr, nc))

                rs, cs = zip(*px)
                r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
                touches_border = (r0 == 0 or c0 == 0 or r1 == h - 1 or c1 == w - 1)
                if col == bg and touches_border:
                    continue

                rel = frozenset((pr - r0, pc - c0) for pr, pc in px)
                nodes.append(
                    RelationalNode(
                        uid=len(nodes),
                        color=col,
                        pixels=frozenset(px),
                        rel_pixels=rel,
                        anchor=(r0, c0),
                        bbox=(r0, c0, r1, c1),
                        area=len(px),
                        is_hole=(col == bg),
                    )
                )

    # Build topological INSIDE hyperedges in O(|V|^2)
    for i, a in enumerate(nodes):
        best_area = float("inf")
        for j, b in enumerate(nodes):
            if i != j and b.area > a.area:
                if (
                    b.bbox[0] <= a.bbox[0]
                    and b.bbox[1] <= a.bbox[1]
                    and b.bbox[2] >= a.bbox[2]
                    and b.bbox[3] >= a.bbox[3]
                ):
                    a.parents.add(b.uid)
                    if b.area < best_area:
                        best_area = b.area
                        a.parent_inside = j

    return nodes


def relational_witness_deduce(demos: List[Tuple[np.ndarray, np.ndarray]]) -> Optional[str]:
    """O(|V|^2) relational inverse witness deduction for containment-driven recoloring."""
    consistent_rule = True
    has_enclosed_hole = False

    for x, y in demos:
        if x.shape != y.shape:
            return None
        nx = lift_relational_hypergraph(x)
        if not nx:
            return None
        node_map = {n.uid: n for n in nx}

        for u in nx:
            target_cols = {int(y[r, c]) for r, c in u.pixels}
            if u.is_hole and u.parent_inside is not None:
                has_enclosed_hole = True
                parent = node_map[u.parent_inside]
                if target_cols != {parent.color}:
                    consistent_rule = False
                    break
            elif not u.is_hole:
                if target_cols != {u.color}:
                    consistent_rule = False
                    break
            else:
                consistent_rule = False
                break

        if not consistent_rule:
            break

    if consistent_rule and has_enclosed_hole:
        return "FILL_HOLES_WITH_ENCLOSING_PARENT_COLOR"
    return None


def execute_relational_rule(grid: np.ndarray, rule: str) -> np.ndarray:
    """Applies a deduced relational witness rule deterministically."""
    out = grid.copy()
    if rule == "FILL_HOLES_WITH_ENCLOSING_PARENT_COLOR":
        nodes = lift_relational_hypergraph(grid)
        node_map = {n.uid: n for n in nodes}
        for u in nodes:
            if u.is_hole and u.parent_inside is not None:
                parent_col = node_map[u.parent_inside].color
                for r, c in u.pixels:
                    out[r, c] = parent_col
    return out


class ObservationalEGraph:
    """Compresses behaviorally equivalent ASTs into congruence classes via 16-byte Blake2b digests."""

    def __init__(self, init_grids: List[np.ndarray]):
        self.eclasses: Dict[bytes, dict] = {}
        root_digest = self.digest(init_grids)
        self.eclasses[root_digest] = {
            "grids": init_grids,
            "best_ast": ("id",),
            "mdl": 0.0,
        }

    @staticmethod
    def digest(grids: List[np.ndarray]) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        for g in grids:
            h.update(g.shape[0].to_bytes(2, "little") + g.shape[1].to_bytes(2, "little") + g.tobytes())
        return h.digest()

    def saturate_step(self, ops: Dict[str, Callable], targets: List[np.ndarray]) -> Optional[tuple]:
        frontier = list(self.eclasses.values())
        for eclass in frontier:
            for name, fn in ops.items():
                nxt = [fn(g) for g in eclass["grids"]]
                if all(ng.shape == y.shape and np.array_equal(ng, y) for ng, y in zip(nxt, targets)):
                    return eclass["best_ast"] + (name,)
                sig = self.digest(nxt)
                new_mdl = eclass["mdl"] + 1.0
                if sig not in self.eclasses or new_mdl < self.eclasses[sig]["mdl"]:
                    self.eclasses[sig] = {
                        "grids": nxt,
                        "best_ast": eclass["best_ast"] + (name,),
                        "mdl": new_mdl,
                    }
        return None


if __name__ == "__main__":
    # Test 1: Stage 1 Relational Witness Deduction (Enclosure recoloring)
    x_demo = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 3, 3, 3, 0],
            [0, 3, 0, 3, 0],
            [0, 3, 3, 3, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    y_demo = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 3, 3, 3, 0],
            [0, 3, 3, 3, 0],
            [0, 3, 3, 3, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    rule = relational_witness_deduce([(x_demo, y_demo)])
    assert rule == "FILL_HOLES_WITH_ENCLOSING_PARENT_COLOR"
    assert np.array_equal(execute_relational_rule(x_demo, rule), y_demo)

    # Test 2: Stage 2 Observational E-Graph Equality Saturation
    g_in = np.array([[1, 2], [3, 4]], dtype=np.int32)
    g_out = np.rot90(g_in, 2)
    ops = {
        "flip_h": np.fliplr,
        "flip_v": np.flipud,
        "rot90": lambda g: np.rot90(g, 1),
    }
    egraph = ObservationalEGraph([g_in])
    sol = None
    for _ in range(3):
        sol = egraph.saturate_step(ops, [g_out])
        if sol is not None:
            break
    assert sol is not None and len(sol) == 3
    print("All MLA-Learning v4.1 reference kernel tests passed successfully.")
