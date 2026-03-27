"""
knowledge.py — Knowledge extraction and prompt building for the PDCMOS agent.

Implements the three knowledge extraction functions described in Sec III-A:
  1. Netlist topology text (MOSFET list)
  2. Physical layout text (column-by-column placement)
  3. Routability report text (unrouted nets + x-ranges)

Also builds the complete ReAct-ready user prompt following the paper's
Appendix Figures 6-8 style.
"""

from __future__ import annotations

from datamodels import Cluster, LayoutCoord, MOSFET, MOSFETType, RoutabilityIssue
from netlist_tools import mosfets_to_text


# ---------------------------------------------------------------------------
# 1. Netlist topology extraction
# ---------------------------------------------------------------------------

def extract_netlist_topology(mosfets: list[MOSFET]) -> str:
    """
    Convert a parsed MOSFET list into a human-readable topology description.

    Args:
        mosfets: Parsed MOSFET objects.

    Returns:
        Multi-line text describing PMOS and NMOS devices.
    """
    pmos = [m for m in mosfets if m.device_type == MOSFETType.PMOS]
    nmos = [m for m in mosfets if m.device_type == MOSFETType.NMOS]

    lines = [
        f"Total transistors: {len(mosfets)} "
        f"({len(pmos)} PMOS, {len(nmos)} NMOS)",
        "",
        "=== PMOS Devices ===",
        mosfets_to_text(pmos) if pmos else "(none)",
        "",
        "=== NMOS Devices ===",
        mosfets_to_text(nmos) if nmos else "(none)",
        "",
    ]

    # Collect all internal nets (exclude power/ground)
    power_nets = {"VDD", "VSS", "VCC", "GND", "AVDD", "AVSS"}
    all_nets: dict[str, list[str]] = {}
    for m in mosfets:
        for net in m.nets:
            if net.upper() not in power_nets:
                all_nets.setdefault(net, []).append(m.name)

    if all_nets:
        lines.append("=== Internal Signal Nets ===")
        for net, devs in sorted(all_nets.items()):
            lines.append(f"  {net}: connected to {devs}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Physical layout extraction
# ---------------------------------------------------------------------------

def extract_physical_layout(layout: list[LayoutCoord]) -> str:
    """
    Convert a list of LayoutCoord records into a human-readable column report.

    Args:
        layout: List of LayoutCoord objects (one per column).

    Returns:
        Text describing the current placement column-by-column.
    """
    if not layout:
        return "No layout information available."

    lines = [
        f"Cell width: {len(layout)} columns",
        "",
        f"{'Col':>4}  {'PMOS Dev':<12} {'PMOS Net':<14} {'NMOS Dev':<12} {'NMOS Net'}",
        "-" * 58,
    ]
    for col in layout:
        lines.append(
            f"{col.column:>4}  {col.pmos_dev:<12} {col.pmos_net:<14} "
            f"{col.nmos_dev:<12} {col.nmos_net}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Routability extraction
# ---------------------------------------------------------------------------

def extract_routability(issues: list[RoutabilityIssue]) -> str:
    """
    Format routability issues into a text description.

    Args:
        issues: List of RoutabilityIssue objects.

    Returns:
        Human-readable routability report.
    """
    if not issues:
        return "No routability issues detected. Layout is fully routable."

    lines = [f"Routability issues ({len(issues)} detected):"]
    for i, issue in enumerate(issues, 1):
        lines.append(
            f"  [{i}] Net '{issue.unrouted_net}' cannot be routed. "
            f"Span: columns {issue.x_start}–{issue.x_end} "
            f"(width {issue.span}). "
            f"Devices involved: {issue.devices}."
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Combined user prompt builder
# ---------------------------------------------------------------------------

_CLUSTER_FORMAT_HINT = """\
When proposing clusters, use the tool calls in this order:
1. getMOSFETsfromnet(nets) to explore which transistors share key signal nets.
2. savepotentialcluster(cluster) to register each promising group.
3. clusterevaluator(clusters) to score your candidates.
4. getbestcluster() to surface the winning set.
5. Respond with Final Answer: <JSON list of clusters>."""


def build_user_prompt(
    cell_name: str,
    mosfets: list[MOSFET],
    layout: list[LayoutCoord],
    routability_issues: list[RoutabilityIssue],
    previous_clusters: list[Cluster] | None = None,
    previous_score: float = 0.0,
    iteration: int = 0,
) -> str:
    """
    Build the full user-facing ReAct prompt injected as the first message.

    Mirrors the knowledge-extraction style from paper Appendix Fig 6-8.

    Args:
        cell_name: Name of the standard cell being optimized.
        mosfets: Parsed MOSFET list.
        layout: Current physical placement.
        routability_issues: Current routing failures.
        previous_clusters: Clusters from the previous iteration (if any).
        previous_score: Score achieved in the last iteration.
        iteration: Current outer-loop iteration number.

    Returns:
        A single multi-line string ready to be sent as the user message.
    """
    topology_text = extract_netlist_topology(mosfets)
    layout_text = extract_physical_layout(layout)
    routability_text = extract_routability(routability_issues)

    prev_section = ""
    if previous_clusters and iteration > 0:
        prev_lines = [
            f"Previous iteration ({iteration}) clusters (score={previous_score:.4f}):"
        ]
        for i, c in enumerate(previous_clusters):
            prev_lines.append(f"  Cluster {i}: {c.devices}")
        prev_section = "\n".join(prev_lines) + "\n\n"

    prompt = f"""\
====================================================
Cell: {cell_name}  |  Optimization Iteration: {iteration + 1}
====================================================

## 1. Netlist Topology
{topology_text}

## 2. Current Physical Layout
{layout_text}

## 3. Routability Report
{routability_text}

## 4. Previous Clustering Result
{prev_section if prev_section else "This is the first iteration — no previous clusters./n"}
## 5. Your Task
Analyze the netlist and current layout to propose MOSFET clusters that:
  - Maximize diffusion sharing between same-type transistors.
  - Group transistors with common gate nets (stacked/mirrored structures).
  - Resolve the routability issues by keeping related devices close together.
  - Minimize the resulting cell width.

{_CLUSTER_FORMAT_HINT}
"""
    return prompt


# ---------------------------------------------------------------------------
# System prompt (paper Sec III-C)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert EDA (Electronic Design Automation) engineer specialising in \
standard-cell layout optimisation for advanced CMOS technology nodes.

Your goal is to propose high-quality MOSFET clustering constraints that will \
minimise cell width (CW) and total wirelength (TWL) while eliminating \
routability violations in an NVCell-style row-based placer.

Rules you MUST follow:
1. Use ONLY the provided tools — getMOSFETsfromnet, savepotentialcluster, \
clusterevaluator, getbestcluster.
2. Think step-by-step: inspect nets, identify diffusion-sharing opportunities, \
save clusters, evaluate, refine.
3. Each cluster should contain BOTH PMOS and NMOS devices where possible, \
so that complementary pairs are placed adjacent.
4. Clusters must not overlap — each MOSFET may appear in only one cluster.
5. After exploring, call getbestcluster() and then state your final answer as:
   Final Answer: <JSON array of clusters>
   where each cluster is a list of MOSFET name strings.
6. Temperature is set to 0.1 — be deliberate and consistent.
7. Maximum 15 tool-call iterations per optimisation pass.
"""
