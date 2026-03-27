"""
tools.py — LangChain tool definitions for the PDCMOS ReAct agent.

Four tools matching Section III-B of the paper:

1. getMOSFETsfromnet   — find all MOSFETs connected to a set of nets
2. savepotentialcluster — save / merge a proposed cluster
3. clusterevaluator    — score clusters using Eq. 1 from paper
4. getbestcluster      — retrieve the highest-scoring cluster set so far

The tools rely on a shared mutable *ToolContext* that is populated before
each agent invocation and holds the parsed MOSFET list + cluster store.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from langchain_core.tools import tool

from datamodels import Cluster, ClusterScore, MOSFET, MOSFETType
from netlist_tools import get_mosfets_from_net, get_mosfets_by_names, mosfets_to_text


# ---------------------------------------------------------------------------
# Shared tool context (populated before each agent run)
# ---------------------------------------------------------------------------

@dataclass
class ToolContext:
    """
    Mutable shared state injected into the tool closures at runtime.

    Usage:
        ctx = ToolContext(mosfets=parsed_list)
        tools = build_tools(ctx)
        agent = create_react_agent(model, tools)
    """
    mosfets: list[MOSFET] = field(default_factory=list)
    candidate_clusters: list[Cluster] = field(default_factory=list)
    best_clusters: list[Cluster] = field(default_factory=list)
    best_score: float = 0.0


# ---------------------------------------------------------------------------
# Cluster scoring — Equation 1 from the paper
# ---------------------------------------------------------------------------

def _score_single_cluster(cluster_devs: list[MOSFET]) -> float:
    """
    Compute per-cluster quality score (Eq. 1).

    Score_c = (diffusion_pairs_PMOS + diffusion_pairs_NMOS
               + min(common_gate_nets_P, common_gate_nets_N))
              / |transistors_c|

    Diffusion pair: two adjacent MOSFETs of the same type whose
    source/drain nets match (enabling diffusion sharing).

    Common gate nets: gate nets shared among PMOS (or NMOS) devices in the
    cluster — indicates stacked / mirrored structures.
    """
    if not cluster_devs:
        return 0.0

    pmos = [m for m in cluster_devs if m.device_type == MOSFETType.PMOS]
    nmos = [m for m in cluster_devs if m.device_type == MOSFETType.NMOS]

    def diffusion_pairs(devs: list[MOSFET]) -> int:
        """Count pairs of devices that share a diffusion net (same type)."""
        count = 0
        for a, b in combinations(devs, 2):
            if {a.drain, a.source} & {b.drain, b.source}:
                count += 1
        return count

    def common_gate_nets(devs: list[MOSFET]) -> int:
        """Count gate nets that appear in more than one device."""
        if len(devs) < 2:
            return 0
        from collections import Counter
        gate_counts = Counter(d.gate for d in devs)
        return sum(1 for cnt in gate_counts.values() if cnt > 1)

    def complementary_pairs(p_devs: list[MOSFET], n_devs: list[MOSFET]) -> int:
        """Count PMOS-NMOS pairs that share the same gate net.
        
        These are the canonical complementary pairs in CMOS layouts —
        e.g. MP1(gate=A) + MN1(gate=A). Placing them together enables
        shared gate-rail contacts and is the primary optimisation target.
        """
        p_gates = {m.gate for m in p_devs}
        n_gates = {m.gate for m in n_devs}
        return len(p_gates & n_gates)

    dp_pmos = diffusion_pairs(pmos)
    dp_nmos = diffusion_pairs(nmos)
    cg_p = common_gate_nets(pmos)
    cg_n = common_gate_nets(nmos)
    shared_gates = min(cg_p, cg_n) if (pmos and nmos) else max(cg_p, cg_n)
    comp_pairs = complementary_pairs(pmos, nmos) if (pmos and nmos) else 0

    numerator = dp_pmos + dp_nmos + shared_gates + comp_pairs
    denominator = len(cluster_devs)
    return numerator / denominator if denominator else 0.0


def score_clusters(clusters: list[Cluster], mosfets: list[MOSFET]) -> ClusterScore:
    """Score a full set of clusters and return a ClusterScore object."""
    per_cluster: dict[int, float] = {}
    for i, cluster in enumerate(clusters):
        devs = get_mosfets_by_names(cluster.devices, mosfets)
        per_cluster[i] = _score_single_cluster(devs)

    total = sum(per_cluster.values())
    return ClusterScore(cluster_scores=per_cluster, total_score=total)


# ---------------------------------------------------------------------------
# Tool factory
# ---------------------------------------------------------------------------

def build_tools(ctx: ToolContext) -> list[Any]:
    """
    Return the four LangChain tools bound to *ctx*.

    All tools operate on (and mutate) the shared ToolContext so that the
    agent's tool calls accumulate state across the ReAct loop.
    """

    # ------------------------------------------------------------------ #
    # Tool 1: getMOSFETsfromnet                                            #
    # ------------------------------------------------------------------ #

    @tool
    def getMOSFETsfromnet(nets: list[str]) -> str:
        """
        Given a list of net names, return all MOSFETs connected to those nets.

        A MOSFET is connected to a net if the net appears as its drain, gate,
        or source terminal.

        Args:
            nets: List of net name strings, e.g. ["NET027", "VDD"].

        Returns:
            A formatted table of matching MOSFETs in SPICE-like format.
        """
        found = get_mosfets_from_net(nets, ctx.mosfets)
        if not found:
            return f"No MOSFETs found connected to nets: {nets}"
        return f"MOSFETs connected to {nets}:\n{mosfets_to_text(found)}"

    # ------------------------------------------------------------------ #
    # Tool 2: savepotentialcluster                                         #
    # ------------------------------------------------------------------ #

    @tool
    def savepotentialcluster(cluster: list[str]) -> str:
        """
        Save a proposed cluster (list of MOSFET names) as a candidate.

        If an existing candidate shares a device with this cluster, the two
        are merged into one (union of their device sets). This prevents
        fragmented overlapping clusters from accumulating.

        Args:
            cluster: List of MOSFET instance names, e.g. ["MP1", "MP2", "MN1"].

        Returns:
            Confirmation message with the current candidate list.
        """
        new_cluster = Cluster(devices=[d.upper() for d in cluster])
        merged = False

        for i, existing in enumerate(ctx.candidate_clusters):
            if existing.shares_device(new_cluster):
                ctx.candidate_clusters[i] = existing.merged_with(new_cluster)
                merged = True
                break

        if not merged:
            ctx.candidate_clusters.append(new_cluster)

        summary = [f"  [{i}] {c.devices}" for i, c in enumerate(ctx.candidate_clusters)]
        action = "merged with existing" if merged else "added as new"
        return (
            f"Cluster {action}. Current candidates ({len(ctx.candidate_clusters)}):\n"
            + "\n".join(summary)
        )

    # ------------------------------------------------------------------ #
    # Tool 3: clusterevaluator                                             #
    # ------------------------------------------------------------------ #

    @tool
    def clusterevaluator(clusters: list[list[str]]) -> str:
        """
        Evaluate a set of clusters using the paper's quality metric (Eq. 1).

        Score_c = (diffusion_pairs_PMOS + diffusion_pairs_NMOS
                   + min(common_gate_nets_P, common_gate_nets_N)) / |devices_c|
        Total score = sum of per-cluster scores.

        Args:
            clusters: List of clusters; each cluster is a list of MOSFET names.

        Returns:
            Per-cluster and total quality scores.
        """
        cluster_objs = [Cluster(devices=[d.upper() for d in c]) for c in clusters]
        cs = score_clusters(cluster_objs, ctx.mosfets)

        lines = [f"Cluster evaluation (total score = {cs.total_score:.4f}):"]
        for i, (idx, sc) in enumerate(cs.cluster_scores.items()):
            lines.append(f"  Cluster {idx} {clusters[i]}: score = {sc:.4f}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Tool 4: getbestcluster                                               #
    # ------------------------------------------------------------------ #

    @tool
    def getbestcluster() -> str:
        """
        Return the highest-scoring cluster set accumulated so far.

        Evaluates all current candidate clusters and returns the full set
        with their total score. Call this after multiple savepotentialcluster
        and clusterevaluator calls to get the final answer.

        Returns:
            JSON-formatted best cluster list and its total score.
        """
        if not ctx.candidate_clusters:
            return "No clusters saved yet. Use savepotentialcluster first."

        cs = score_clusters(ctx.candidate_clusters, ctx.mosfets)
        ctx.best_score = cs.total_score
        ctx.best_clusters = list(ctx.candidate_clusters)

        result = {
            "total_score": round(cs.total_score, 4),
            "clusters": [c.devices for c in ctx.candidate_clusters],
            "per_cluster_scores": {
                str(k): round(v, 4) for k, v in cs.cluster_scores.items()
            },
        }
        return json.dumps(result, indent=2)

    return [getMOSFETsfromnet, savepotentialcluster, clusterevaluator, getbestcluster]
