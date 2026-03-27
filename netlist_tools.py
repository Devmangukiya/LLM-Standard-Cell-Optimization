"""
netlist_tools.py — SPICE netlist parser and MOSFET query helpers.

Supported netlist format (SPICE subset):
    M<name> <drain> <gate> <source> <bulk> <model> [W=... L=...]

Lines starting with '*' or '$' are comments and are skipped.
The subckt declaration (.SUBCKT / .ENDS) is parsed for context but not
required — bare transistor lists are also accepted.
"""

from __future__ import annotations

import re
from typing import Optional

from datamodels import MOSFET, MOSFETType


# ---------------------------------------------------------------------------
# SPICE parser
# ---------------------------------------------------------------------------

_MOSFET_RE = re.compile(
    r"^\s*(M\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)",
    re.IGNORECASE,
)

# Known PMOS model substrings (case-insensitive)
_PMOS_HINTS = {"pmos", "pfet", "pch", "_p", "mp", "p18", "p33"}


def _is_pmos_model(model_name: str) -> bool:
    """Heuristically decide if a SPICE model name refers to a PMOS device."""
    m = model_name.lower()
    return any(hint in m for hint in _PMOS_HINTS)


def parse_spice(netlist_str: str) -> list[MOSFET]:
    """
    Parse a SPICE netlist string and return a list of MOSFET objects.

    Args:
        netlist_str: Raw multi-line SPICE text.

    Returns:
        List of MOSFET instances (preserves order of appearance).
    """
    mosfets: list[MOSFET] = []
    for line in netlist_str.splitlines():
        stripped = line.strip()
        # Skip comments and empty lines
        if not stripped or stripped.startswith(("*", "$", ".", "+")):
            continue
        # Only process lines that start with 'M' (MOSFET instances)
        if not stripped.upper().startswith("M"):
            continue

        m = _MOSFET_RE.match(stripped)
        if not m:
            continue

        name, drain, gate, source, _bulk, model = m.groups()
        device_type = MOSFETType.PMOS if _is_pmos_model(model) else MOSFETType.NMOS

        mosfets.append(
            MOSFET(
                name=name.upper(),
                d=drain,
                g=gate,
                s=source,
                type=device_type,
            )
        )

    return mosfets


# ---------------------------------------------------------------------------
# Net-based query helpers
# ---------------------------------------------------------------------------

def get_mosfets_from_net(
    nets: list[str],
    mosfets: list[MOSFET],
) -> list[MOSFET]:
    """
    Return all MOSFETs connected to *any* of the specified nets.

    A MOSFET is considered connected to a net if the net appears as its
    drain, gate, or source.

    Args:
        nets: List of net names to search for.
        mosfets: Full parsed MOSFET list.

    Returns:
        Deduplicated list of MOSFETs touching at least one of *nets*,
        preserving original order.
    """
    net_set = {n.upper() for n in nets}
    seen: set[str] = set()
    result: list[MOSFET] = []
    for mos in mosfets:
        if mos.nets & net_set and mos.name not in seen:
            seen.add(mos.name)
            result.append(mos)
    return result


def get_mosfet_by_name(name: str, mosfets: list[MOSFET]) -> Optional[MOSFET]:
    """Look up a single MOSFET by instance name (case-insensitive)."""
    target = name.upper()
    for mos in mosfets:
        if mos.name == target:
            return mos
    return None


def get_mosfets_by_names(names: list[str], mosfets: list[MOSFET]) -> list[MOSFET]:
    """Return MOSFETs whose names are in *names* (case-insensitive)."""
    target_set = {n.upper() for n in names}
    return [m for m in mosfets if m.name in target_set]


def mosfets_to_text(mosfets: list[MOSFET]) -> str:
    """Format a list of MOSFETs as a readable multi-line string."""
    if not mosfets:
        return "(none)"
    lines = ["Name       Type   Drain        Gate         Source"]
    lines.append("-" * 58)
    for m in mosfets:
        lines.append(
            f"{m.name:<10} {m.device_type.value:<6} {m.drain:<12} {m.gate:<12} {m.source}"
        )
    return "\n".join(lines)
