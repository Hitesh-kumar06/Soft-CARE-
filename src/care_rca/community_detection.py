"""Heuristic community detection on weighted Service Call Graphs (Algorithm 2)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import networkx as nx

CommunityTraversalMode = Literal["outgoing_only", "bidirectional"]
CommunitySortMode = Literal["descending", "ascending"]


@dataclass(frozen=True)
class CommunityResult:
    """Detected service communities and empty-graph status."""

    communities: dict[int, tuple[str, ...]]
    node_to_community: dict[str, int]
    raw_scores: dict[int, float]
    is_empty: bool


def _iter_candidate_neighbors(
    graph: nx.DiGraph,
    current_node: str,
    traversal: CommunityTraversalMode,
) -> list[tuple[str, float]]:
    """Return neighbor nodes and connecting edge weights in traversal order."""
    neighbors: list[tuple[str, float]] = [
        (str(neighbor), float(data.get("weight", 1.0)))
        for _, neighbor, data in graph.out_edges(current_node, data=True)
    ]
    if traversal == "bidirectional":
        neighbors.extend(
            (str(predecessor), float(data.get("weight", 1.0)))
            for predecessor, _, data in graph.in_edges(current_node, data=True)
        )
    return neighbors


def detect_communities_heuristic(
    graph: nx.DiGraph,
    weight_threshold: float = 1.0,
    traversal: CommunityTraversalMode = "outgoing_only",
    sort_order: CommunitySortMode = "descending",
) -> CommunityResult:
    """Partition an SCG into cohesive communities via Algorithm 2 / find_weighted_groups."""
    if traversal not in ("outgoing_only", "bidirectional"):
        raise ValueError(f"Unsupported traversal mode: {traversal}")
    if sort_order not in ("descending", "ascending"):
        raise ValueError(f"Unsupported sort order: {sort_order}")

    if graph.number_of_nodes() == 0:
        return CommunityResult(
            communities={},
            node_to_community={},
            raw_scores={},
            is_empty=True,
        )

    outgoing_weight_sums: dict[str, float] = {
        str(node): sum(float(data.get("weight", 1.0)) for _, _, data in graph.out_edges(node, data=True))
        for node in graph.nodes()
    }
    # Preserve Python's stable sort order on tied outgoing weights so authors mode matches find_weighted_groups.
    if sort_order == "descending":
        sorted_nodes = sorted(outgoing_weight_sums.items(), key=lambda item: -item[1])
    else:
        sorted_nodes = sorted(outgoing_weight_sums.items(), key=lambda item: item[1])

    communities: dict[int, tuple[str, ...]] = {}
    node_to_community: dict[str, int] = {}
    raw_scores: dict[int, float] = {}
    added_nodes: set[str] = set()
    current_group = 0

    for seed_node, seed_weight in sorted_nodes:
        if seed_node in added_nodes:
            continue

        group_nodes: list[str] = []
        group_score = seed_weight
        pending_queue: deque[str] = deque([seed_node])

        while pending_queue:
            current_node = pending_queue.popleft()
            if current_node in added_nodes:
                continue

            group_nodes.append(current_node)
            added_nodes.add(current_node)
            node_to_community[current_node] = current_group

            for neighbor, edge_weight in _iter_candidate_neighbors(graph, current_node, traversal):
                if edge_weight > weight_threshold and neighbor not in added_nodes:
                    pending_queue.append(neighbor)
                    group_score += edge_weight

        communities[current_group] = tuple(group_nodes)
        raw_scores[current_group] = group_score
        current_group += 1

    return CommunityResult(
        communities=communities,
        node_to_community=node_to_community,
        raw_scores=raw_scores,
        is_empty=False,
    )
