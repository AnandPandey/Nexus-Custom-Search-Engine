"""PageRank by power iteration over the crawled link graph."""

import math


def pagerank(
    nodes: list[int],
    edges: dict[int, set[int]],
    damping: float = 0.85,
    tolerance: float = 1e-9,
    max_iterations: int = 100,
) -> dict[int, float]:
    """Ranks sum to 1. Pages without links out spread their rank over all pages."""
    if not nodes:
        return {}
    known = set(nodes)
    out = {node: [t for t in edges.get(node, ()) if t in known and t != node] for node in nodes}
    rank = dict.fromkeys(nodes, 1 / len(nodes))
    for _ in range(max_iterations):
        dangling = sum(rank[node] for node in nodes if not out[node])
        base = (1 - damping + damping * dangling) / len(nodes)
        following = dict.fromkeys(nodes, base)
        for node, targets in out.items():
            if targets:
                share = damping * rank[node] / len(targets)
                for target in targets:
                    following[target] += share
        change = sum(abs(following[node] - rank[node]) for node in nodes)
        rank = following
        if change < tolerance:
            break
    return rank


def normalize(ranks: dict[int, float]) -> dict[int, float]:
    """Log-scale to 0..1: raw PageRank follows a power law and would swamp the text score."""
    if not ranks:
        return {}
    logs = {node: math.log(rank) for node, rank in ranks.items()}
    low, high = min(logs.values()), max(logs.values())
    if high - low < 1e-12:
        return dict.fromkeys(ranks, 0.0)
    return {node: (value - low) / (high - low) for node, value in logs.items()}
