"""
mock_nvcell.py — Simulated NVCell layout generator and routability evaluator.

In the real PDCMOS flow, NVCell is a proprietary commercial placer/router.
This module provides deterministic mock versions for demonstration and testing:

  generate_layout()    — assign MOSFETs to columns based on cluster order,
                         computing a simulated cell-width reduction.
  evaluate_routability() — flag nets whose devices span more than a threshold
                           number of columns.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict

from datamodels import Cluster, LayoutCoord, MOSFET, MOSFETType, RoutabilityIssue
from netlist_tools import get_mosfets_by_names


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Columns required per MOSFET (simplified: each device takes 1 column)
COLS_PER_DEVICE = 1
# Maximum allowable net span (columns) before flagged as unroutable
ROUTABILITY_THRESHOLD = 6
# Minimum CW reduction achievable (fraction) per unit of score improvement
CW_REDUCTION_PER_SCORE = 0.04   # 4 % per score unit, capped below


# ---------------------------------------------------------------------------
# Layout generation
# ---------------------------------------------------------------------------

def generate_layout(
    clusters: list[Cluster],
    mosfets: list[MOSFET],
    previous_cell_width: int = 0,
    cluster_score: float = 0.0,
    seed: int = 42,
) -> tuple[list[LayoutCoord], int]:
    """
    Simulate NVCell placement given cluster constraints.

    Algorithm:
      1. Place clustered PMOS and NMOS devices side-by-side within each cluster.
      2. Append unclustered MOSFETs after clustered ones.
      3. The number of columns equals the maximum of PMOS and NMOS device counts
         (NVCell places in a single row per type).
      4. Apply a score-proportional CW reduction relative to previous CW.

    Args:
        clusters: List of Cluster objects proposed by the agent.
        mosfets: Full parsed MOSFET list.
        previous_cell_width: Cell width from the prior iteration (0 = initial).
        cluster_score: Quality score from clusterevaluator.
        seed: RNG seed for reproducibility.

    Returns:
        Tuple of (layout, cell_width).
    """
    rng = random.Random(seed + int(cluster_score * 1000))

    # Determine device ordering based on clusters
    clustered_names: set[str] = set()
    ordered_pmos: list[MOSFET] = []
    ordered_nmos: list[MOSFET] = []

    for cluster in clusters:
        devs = get_mosfets_by_names(cluster.devices, mosfets)
        p = [d for d in devs if d.device_type == MOSFETType.PMOS]
        n = [d for d in devs if d.device_type == MOSFETType.NMOS]
        ordered_pmos.extend(p)
        ordered_nmos.extend(n)
        clustered_names.update(d.name for d in devs)

    # Append unclustered devices
    for m in mosfets:
        if m.name not in clustered_names:
            if m.device_type == MOSFETType.PMOS:
                ordered_pmos.append(m)
            else:
                ordered_nmos.append(m)

    # Cell width = max of PMOS and NMOS device counts
    raw_cw = max(len(ordered_pmos), len(ordered_nmos), 1)

    # Apply score-based CW reduction
    if previous_cell_width > 0 and cluster_score > 0:
        # Cap reduction at 20 %
        reduction_frac = min(cluster_score * CW_REDUCTION_PER_SCORE, 0.20)
        # Add small random perturbation ±1 %
        reduction_frac += rng.uniform(-0.01, 0.01)
        reduction_frac = max(reduction_frac, 0.0)
        new_cw = math.ceil(previous_cell_width * (1.0 - reduction_frac))
        # Never grow the layout
        cell_width = min(raw_cw, new_cw)
    else:
        cell_width = raw_cw

    # Build LayoutCoord list
    layout: list[LayoutCoord] = []
    for col in range(cell_width):
        pdev = ordered_pmos[col] if col < len(ordered_pmos) else None
        ndev = ordered_nmos[col] if col < len(ordered_nmos) else None

        layout.append(
            LayoutCoord(
                column=col,
                pmos_dev=pdev.name if pdev else "",
                pmos_net=pdev.drain if pdev else "",  # use drain as representative net
                nmos_dev=ndev.name if ndev else "",
                nmos_net=ndev.drain if ndev else "",
            )
        )

    return layout, cell_width


# ---------------------------------------------------------------------------
# Routability evaluation
# ---------------------------------------------------------------------------

def evaluate_routability(
    layout: list[LayoutCoord],
    mosfets: list[MOSFET],
    threshold: int = ROUTABILITY_THRESHOLD,
) -> list[RoutabilityIssue]:
    """
    Simulate routability analysis on the current layout.

    Strategy:
      For each internal signal net, find all columns that contain a device
      connected to that net.  If the span (max_col - min_col) exceeds
      *threshold*, flag it as a routability violation.

    Args:
        layout: Current column layout.
        mosfets: Parsed MOSFET list (needed for net-to-device mapping).
        threshold: Column-span limit beyond which routing is considered failed.

    Returns:
        List of RoutabilityIssue objects.
    """
    # Build net → column positions (and involved devices) map
    net_positions: dict[str, list[int]] = defaultdict(list)
    net_devices: dict[str, list[str]] = defaultdict(list)

    col_to_pdev = {col.column: col.pmos_dev for col in layout if col.pmos_dev}
    col_to_ndev = {col.column: col.nmos_dev for col in layout if col.nmos_dev}

    # Map device name → MOSFET
    dev_map = {m.name: m for m in mosfets}

    for col in layout:
        for dev_name in [col.pmos_dev, col.nmos_dev]:
            if not dev_name:
                continue
            m = dev_map.get(dev_name)
            if not m:
                continue
            for net in m.nets:
                # Skip power nets
                if net.upper() in {"VDD", "VSS", "VCC", "GND", "AVDD", "AVSS"}:
                    continue
                net_positions[net].append(col.column)
                net_devices[net].append(dev_name)

    issues: list[RoutabilityIssue] = []
    for net, positions in net_positions.items():
        if len(positions) < 2:
            continue
        span_start = min(positions)
        span_end = max(positions)
        if span_end - span_start > threshold:
            # Deduplicate device list
            devs = list(dict.fromkeys(net_devices[net]))
            issues.append(
                RoutabilityIssue(
                    unrouted_net=net,
                    x_start=span_start,
                    x_end=span_end,
                    devices=devs,
                )
            )

    return issues
