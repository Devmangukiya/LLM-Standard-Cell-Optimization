"""
datamodels.py — Pydantic v2 data models for the PDCMOS ReAct agent.

Models mirror the data structures described in the paper:
  "LLM for Standard Cell Layout Design Optimization" (IEEE 2024).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class MOSFETType(str, Enum):
    PMOS = "PMOS"
    NMOS = "NMOS"


# ---------------------------------------------------------------------------
# Core device models
# ---------------------------------------------------------------------------

class MOSFET(BaseModel):
    """A single MOSFET transistor parsed from a SPICE netlist."""

    name: str = Field(..., description="Instance name, e.g. 'MP1' or 'MN3'")
    drain: str = Field(..., alias="d", description="Drain net name")
    gate: str = Field(..., alias="g", description="Gate net name")
    source: str = Field(..., alias="s", description="Source net name")
    device_type: MOSFETType = Field(..., alias="type", description="PMOS or NMOS")

    model_config = {"populate_by_name": True}

    @property
    def nets(self) -> set[str]:
        """All nets connected to this transistor."""
        return {self.drain, self.gate, self.source}

    def shares_net(self, other: "MOSFET") -> bool:
        """True if this MOSFET shares at least one net with *other*."""
        return bool(self.nets & other.nets)

    def shares_diffusion(self, other: "MOSFET") -> bool:
        """True if drain or source of *self* matches drain or source of *other*."""
        self_diff = {self.drain, self.source}
        other_diff = {other.drain, other.source}
        return bool(self_diff & other_diff)

    def __repr__(self) -> str:
        return (
            f"MOSFET({self.name}, d={self.drain}, g={self.gate}, "
            f"s={self.source}, type={self.device_type.value})"
        )


class Cluster(BaseModel):
    """A group of MOSFETs proposed to be placed adjacent in the layout."""

    devices: list[str] = Field(
        ..., description="List of MOSFET instance names in this cluster"
    )

    @property
    def is_empty(self) -> bool:
        return len(self.devices) == 0

    def shares_device(self, other: "Cluster") -> bool:
        return bool(set(self.devices) & set(other.devices))

    def merged_with(self, other: "Cluster") -> "Cluster":
        """Return a new cluster combining both device sets (deduplicated)."""
        combined = list(dict.fromkeys(self.devices + other.devices))
        return Cluster(devices=combined)

    def __repr__(self) -> str:
        return f"Cluster({self.devices})"


# ---------------------------------------------------------------------------
# Physical layout models
# ---------------------------------------------------------------------------

class LayoutCoord(BaseModel):
    """
    A single column entry from the NVCell placement result.

    Columns are numbered left-to-right. Each column contains one PMOS
    device slot (top rail) and one NMOS device slot (bottom rail).
    """

    column: int = Field(..., description="Column index (0-based)")
    pmos_net: str = Field("", description="Net name on PMOS source/drain in this column")
    pmos_dev: str = Field("", description="PMOS device instance name occupying this column")
    nmos_net: str = Field("", description="Net name on NMOS source/drain in this column")
    nmos_dev: str = Field("", description="NMOS device instance name occupying this column")

    def __repr__(self) -> str:
        return (
            f"Col{self.column}: P={self.pmos_dev}({self.pmos_net}) "
            f"N={self.nmos_dev}({self.nmos_net})"
        )


# ---------------------------------------------------------------------------
# Routability models
# ---------------------------------------------------------------------------

class RoutabilityIssue(BaseModel):
    """
    A single routing failure reported by the layout tool.

    When two devices that share a net are placed far apart, a long wire
    must cross other devices — NVCell flags this as a routability issue.
    """

    unrouted_net: str = Field(..., description="Net that cannot be routed")
    x_start: int = Field(..., description="Leftmost column involved")
    x_end: int = Field(..., description="Rightmost column involved")
    devices: list[str] = Field(
        default_factory=list,
        description="Device names involved in the routing conflict",
    )

    @property
    def span(self) -> int:
        return self.x_end - self.x_start

    def __repr__(self) -> str:
        return (
            f"RoutIssue(net={self.unrouted_net}, "
            f"cols={self.x_start}-{self.x_end}, devs={self.devices})"
        )


# ---------------------------------------------------------------------------
# Cluster score
# ---------------------------------------------------------------------------

class ClusterScore(BaseModel):
    """Result of evaluating a set of clusters via the paper's Eq. 1 metric."""

    cluster_scores: dict[int, float] = Field(
        default_factory=dict,
        description="Per-cluster score indexed by cluster position",
    )
    total_score: float = Field(0.0, description="Sum of per-cluster scores")

    def __repr__(self) -> str:
        return f"ClusterScore(total={self.total_score:.4f}, per_cluster={self.cluster_scores})"


# ---------------------------------------------------------------------------
# Global agent state
# ---------------------------------------------------------------------------

class AgentState(BaseModel):
    """
    Mutable state carried through the ReAct optimization loop.

    This object is updated after each iteration (knowledge extraction → agent
    → mock NVCell → routability evaluation).
    """

    cell_name: str = Field(..., description="Target cell name, e.g. 'OA333X1'")
    netlist_str: str = Field(..., description="Raw SPICE netlist text")
    mosfets: list[MOSFET] = Field(
        default_factory=list, description="Parsed MOSFET list"
    )

    # Cluster candidates accumulated during agent tool calls
    candidate_clusters: list[Cluster] = Field(default_factory=list)
    # Best clusters selected by agent's Final Answer
    best_clusters: list[Cluster] = Field(default_factory=list)
    best_score: float = Field(0.0)

    # Physical layout state
    layout: list[LayoutCoord] = Field(
        default_factory=list, description="Current column layout"
    )
    cell_width: int = Field(0, description="Current cell width (number of columns)")
    initial_cell_width: int = Field(0, description="CW before any optimisation")

    # Routability
    routability_issues: list[RoutabilityIssue] = Field(default_factory=list)

    # History across outer loop iterations
    history: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Per-iteration records: {iteration, clusters, score, cw, issues}",
    )

    iteration: int = Field(0, description="Current outer-loop iteration index")

    model_config = {"arbitrary_types_allowed": True}
