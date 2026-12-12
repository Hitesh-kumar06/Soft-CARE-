"""Node and community PageRank scoring (CARE Paper Section III-C2, Equation 4)."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from care_rca.community_detection import CommunityResult


@dataclass(frozen=True)
class NodeRankingResult:
    """Combined node-and-community importance scores and empty-graph status."""

    node_scores: dict[str, float]
    community_scores: dict[int, float]
    pagerank_scores: dict[str, float]
    is_empty: bool
    empty_reason: str | None


def build_community_supergraph(
    graph: nx.DiGraph,
    community_result: CommunityResult,
) -> nx.Graph:
    """Build an undirected supergraph whose nodes are communities and edge weights sum across members.

    Paper Section III-C2 (p. 7) does not specify supergraph directionality; both
    authors and paper profiles use undirected nx.Graph() as in global_combinational_Page_rank2.
    """
    community_graph = nx.Graph()
    for community_id in community_result.communities:
        community_graph.add_node(community_id)

    for source, target, data in graph.edges(data=True):
        edge_weight = float(data.get("weight", 1.0))
        source_community = community_result.node_to_community[str(source)]
        target_community = community_result.node_to_community[str(target)]
        if community_graph.has_edge(source_community, target_community):
            community_graph[source_community][target_community]["weight"] += edge_weight
        else:
            community_graph.add_edge(source_community, target_community, weight=edge_weight)

    return community_graph


def rank_nodes_with_communities(
    graph: nx.DiGraph,
    community_result: CommunityResult,
    alpha: float = 0.85,
    node_score_weight: float = 0.2,
    community_score_weight: float = 0.8,
) -> NodeRankingResult:
    """Compute Eq. (4) importance score combining node PageRank and community PageRank."""
    if graph.number_of_nodes() == 0 or community_result.is_empty:
        return NodeRankingResult(
            node_scores={},
            community_scores={},
            pagerank_scores={},
            is_empty=True,
            empty_reason="empty_graph",
        )

    pagerank_scores: dict[str, float] = {
        str(node): float(score)
        for node, score in nx.pagerank(graph, weight="weight", alpha=alpha).items()
    }
    community_graph = build_community_supergraph(graph, community_result)
    community_scores: dict[int, float] = {
        int(community_id): float(score)
        for community_id, score in nx.pagerank(
            community_graph, weight="weight", alpha=alpha
        ).items()
    }

    node_scores: dict[str, float] = {}
    for community_id, member_nodes in community_result.communities.items():
        community_score = community_scores[community_id]
        for node in member_nodes:
            node_scores[node] = (
                (node_score_weight * pagerank_scores[node])
                + (community_score_weight * community_score)
            ) / 2.0

    return NodeRankingResult(
        node_scores=node_scores,
        community_scores=community_scores,
        pagerank_scores=pagerank_scores,
        is_empty=False,
        empty_reason=None,
    )
