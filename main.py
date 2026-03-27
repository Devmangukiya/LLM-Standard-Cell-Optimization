"""
main.py — CLI entry point for the PDCMOS ReAct optimisation loop.

Uses argparse (stdlib) to avoid typer/click version compatibility issues.

Usage:
    python main.py --help
    python main.py optimize --netlist sample_data/oa333x1.spice \
                   --initial-layout sample_data/oa333x1_layout.json \
                   --target-cell OA333X1 \
                   --iterations 3
    python main.py parse-netlist sample_data/oa333x1.spice
    python main.py score-clusters '[["MP1","MN1"],["MP2","MN2"]]'
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from rich import print as rprint
from rich.console import Console
from rich.table import Table

load_dotenv()

# Local imports
from agent import run_agent
from datamodels import AgentState, Cluster, LayoutCoord, MOSFET, RoutabilityIssue
from mock_nvcell import evaluate_routability, generate_layout
from netlist_tools import parse_spice, mosfets_to_text
from tools import score_clusters


console = Console()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_netlist(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_layout(path: Path) -> list[LayoutCoord]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [LayoutCoord(**col) for col in data["columns"]]


def _load_routability(path: Optional[Path]) -> list[RoutabilityIssue]:
    if path is None or not path.exists():
        return []
    issues: list[RoutabilityIssue] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        net = parts[0]
        x_start = int(parts[1])
        x_end = int(parts[2])
        devices = parts[3:] if len(parts) > 3 else []
        issues.append(
            RoutabilityIssue(unrouted_net=net, x_start=x_start, x_end=x_end, devices=devices)
        )
    return issues


def _print_iteration_table(history: list[dict]) -> None:
    table = Table(title="Optimisation History", show_lines=True)
    table.add_column("Iter", style="cyan", justify="right")
    table.add_column("Cell Width", justify="right")
    table.add_column("CW delta%", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Route Issues", justify="right")
    table.add_column("Clusters")

    for record in history:
        cw_delta = record.get("cw_delta_pct", 0.0)
        delta_str = f"{cw_delta:+.2f}%" if record["iteration"] > 0 else "-"
        color = "green" if cw_delta < 0 else ("red" if cw_delta > 0 else "white")
        table.add_row(
            str(record["iteration"] + 1),
            str(record["cell_width"]),
            f"[{color}]{delta_str}[/{color}]",
            f"{record['score']:.4f}",
            str(record["num_issues"]),
            ", ".join(str(c) for c in record["clusters"]) or "(none)",
        )

    console.print(table)


# ---------------------------------------------------------------------------
# Sub-command handlers
# ---------------------------------------------------------------------------

def cmd_optimize(args: argparse.Namespace) -> None:
    """Run the full ReAct optimisation loop."""

    netlist_path = Path(args.netlist)
    layout_path = Path(args.initial_layout)
    rout_path = Path(args.routability) if args.routability else None
    output_path = Path(args.output)
    effective_model = args.model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    iterations = max(1, min(args.iterations, 50))
    verbose = not args.no_verbose

    # Validate paths
    for p, label in [(netlist_path, "netlist"), (layout_path, "initial-layout")]:
        if not p.exists():
            rprint(f"[bold red]ERROR[/bold red]: {label} file not found: {p}")
            sys.exit(1)

    # Check Groq API key
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key or api_key.startswith("your_"):
        rprint(
            "[bold red]ERROR[/bold red]: GROQ_API_KEY not set. "
            "Copy .env.example to .env and fill in your Groq API key."
        )
        sys.exit(1)

    os.environ["GROQ_MODEL"] = effective_model

    # ------------------------------------------------------------------
    # Load inputs
    # ------------------------------------------------------------------
    rprint(f"\n[bold cyan]Loading inputs for cell: {args.target_cell}[/bold cyan]")
    netlist_str = _load_netlist(netlist_path)
    mosfets: list[MOSFET] = parse_spice(netlist_str)
    initial_layout_coords = _load_layout(layout_path)
    initial_issues = _load_routability(rout_path)
    initial_cw = len([c for c in initial_layout_coords if c.pmos_dev or c.nmos_dev])
    if initial_cw == 0:
        initial_cw = len(initial_layout_coords)

    rprint(f"  Parsed {len(mosfets)} MOSFETs | Initial CW = {initial_cw} columns")
    rprint(f"  Initial routability issues: {len(initial_issues)}")
    rprint(f"  Model: {effective_model} | Iterations: {iterations}")

    # ------------------------------------------------------------------
    # Initialise state
    # ------------------------------------------------------------------
    state = AgentState(
        cell_name=args.target_cell,
        netlist_str=netlist_str,
        mosfets=mosfets,
        layout=initial_layout_coords,
        cell_width=initial_cw,
        initial_cell_width=initial_cw,
        routability_issues=initial_issues,
    )

    state.history.append(
        {
            "iteration": 0,
            "cell_width": initial_cw,
            "cw_delta_pct": 0.0,
            "score": 0.0,
            "num_issues": len(initial_issues),
            "clusters": [],
        }
    )

    # ------------------------------------------------------------------
    # Optimisation loop
    # ------------------------------------------------------------------
    for iter_idx in range(iterations):
        state.iteration = iter_idx
        rprint(f"\n[bold yellow]Iteration {iter_idx + 1}/{iterations}[/bold yellow]")

        state = run_agent(state, verbose=verbose)

        cs = score_clusters(state.best_clusters, state.mosfets)
        new_layout, new_cw = generate_layout(
            clusters=state.best_clusters,
            mosfets=state.mosfets,
            previous_cell_width=state.cell_width,
            cluster_score=cs.total_score,
            seed=iter_idx,
        )
        new_issues = evaluate_routability(new_layout, state.mosfets)

        cw_delta_pct = (
            (new_cw - state.cell_width) / state.cell_width * 100
            if state.cell_width > 0
            else 0.0
        )

        state.layout = new_layout
        state.cell_width = new_cw
        state.routability_issues = new_issues
        state.best_score = cs.total_score

        state.history.append(
            {
                "iteration": iter_idx + 1,
                "cell_width": new_cw,
                "cw_delta_pct": round(cw_delta_pct, 3),
                "score": round(cs.total_score, 4),
                "num_issues": len(new_issues),
                "clusters": [c.devices for c in state.best_clusters],
            }
        )

        rprint(
            f"  CW: {new_cw} cols | Score: {cs.total_score:.4f} | "
            f"Issues: {len(new_issues)} | dCW: {cw_delta_pct:+.2f}%"
        )

        # Only stop early if there WERE issues to fix and they are now resolved,
        # or if the layout converged (no improvement for 3 consecutive iterations).
        if not new_issues and len(initial_issues) > 0:
            rprint("  Layout is fully routable. Stopping early.")
            break

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    rprint("\n[bold green]=== Optimisation Complete ===[/bold green]")
    _print_iteration_table(state.history)

    final_cw = state.cell_width
    total_reduction = (state.initial_cell_width - final_cw) / state.initial_cell_width * 100
    rprint(
        f"\n[bold]Total CW reduction: {total_reduction:.2f}% "
        f"({state.initial_cell_width} -> {final_cw} columns)[/bold]"
    )

    # Find the iteration(s) with the highest score
    valid_scores = [h["score"] for h in state.history if h["iteration"] > 0]
    max_score = max(valid_scores) if valid_scores else 0.0
    best_iterations = [
        h for h in state.history 
        if h["iteration"] > 0 and h["score"] == max_score
    ]

    # Save results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_data = {
        "cell": args.target_cell,
        "model": effective_model,
        "iterations_run": len(state.history) - 1,
        "initial_cell_width": state.initial_cell_width,
        "final_cell_width": state.cell_width,
        "cw_reduction_pct": round(total_reduction, 3),
        "final_score": round(state.best_score, 4),
        "max_score_achieved": max_score,
        "best_scoring_iterations": best_iterations,
        "remaining_issues": len(state.routability_issues),
        "best_clusters": [c.devices for c in state.best_clusters],
        "history": state.history,
    }
    output_path.write_text(json.dumps(result_data, indent=2), encoding="utf-8")
    rprint(f"\nResults saved to [cyan]{output_path}[/cyan]")


def cmd_parse_netlist(args: argparse.Namespace) -> None:
    """Parse a SPICE netlist and print the MOSFET table."""
    path = Path(args.netlist_file)
    if not path.exists():
        rprint(f"[bold red]ERROR[/bold red]: File not found: {path}")
        sys.exit(1)
    mosfets = parse_spice(path.read_text(encoding="utf-8"))
    rprint(f"\n[bold]Parsed {len(mosfets)} MOSFETs from {path.name}:[/bold]\n")
    print(mosfets_to_text(mosfets))


def cmd_score_clusters(args: argparse.Namespace) -> None:
    """Score a JSON cluster set against a netlist."""
    path = Path(args.netlist)
    if not path.exists():
        rprint(f"[bold red]ERROR[/bold red]: Netlist not found: {path}")
        sys.exit(1)
    mosfets = parse_spice(path.read_text(encoding="utf-8"))
    raw = json.loads(args.clusters_json)
    clusters = [Cluster(devices=c) for c in raw]
    cs = score_clusters(clusters, mosfets)
    rprint(f"\n[bold]Cluster Score:[/bold] {cs.total_score:.4f}")
    for i, (k, v) in enumerate(cs.cluster_scores.items()):
        rprint(f"  Cluster {k} {clusters[i].devices}: {v:.4f}")


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdcmos-agent",
        description="LLM ReAct agent for standard cell layout optimisation (PDCMOS 2024).",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # ---- optimize ----
    p_opt = sub.add_parser(
        "optimize",
        help="Run the full ReAct optimisation loop.",
        aliases=["opt"],
    )
    p_opt.add_argument(
        "--netlist", "-n",
        default="sample_data/oa333x1.spice",
        help="Path to the SPICE netlist file. (default: sample_data/oa333x1.spice)",
    )
    p_opt.add_argument(
        "--initial-layout", "-l",
        dest="initial_layout",
        default="sample_data/oa333x1_layout.json",
        help="Path to the initial layout JSON file. (default: sample_data/oa333x1_layout.json)",
    )
    p_opt.add_argument(
        "--routability", "-r",
        default="",
        help="Optional path to initial routability report text file.",
    )
    p_opt.add_argument(
        "--target-cell", "-c",
        dest="target_cell",
        default="OA333X1",
        help="Target cell name. (default: OA333X1)",
    )
    p_opt.add_argument(
        "--iterations", "-i",
        type=int,
        default=3,
        help="Number of outer optimisation iterations (1-10). (default: 3)",
    )
    p_opt.add_argument(
        "--model", "-m",
        default="",
        help="Groq model name. Defaults to GROQ_MODEL env var or openai/gpt-oss-120b.",
    )
    p_opt.add_argument(
        "--output", "-o",
        default="results/results.json",
        help="Path to write JSON results. (default: results/results.json)",
    )
    p_opt.add_argument(
        "--no-verbose",
        dest="no_verbose",
        action="store_true",
        default=False,
        help="Suppress the ReAct trace from stdout.",
    )

    # ---- parse-netlist ----
    p_parse = sub.add_parser(
        "parse-netlist",
        help="Parse a SPICE netlist and display the MOSFET table.",
    )
    p_parse.add_argument("netlist_file", help="Path to the SPICE netlist.")

    # ---- score-clusters ----
    p_score = sub.add_parser(
        "score-clusters",
        help="Score a JSON cluster set without running the full agent.",
    )
    p_score.add_argument(
        "clusters_json",
        help='JSON array of clusters, e.g. \'[["MP1","MN1"],["MP2","MN2"]]\'',
    )
    p_score.add_argument(
        "--netlist", "-n",
        default="sample_data/oa333x1.spice",
        help="SPICE netlist to score against.",
    )

    return parser


def main() -> None:
    parser = build_parser()

    # Show help if no command given
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)

    args = parser.parse_args()

    if args.command in ("optimize", "opt"):
        cmd_optimize(args)
    elif args.command == "parse-netlist":
        cmd_parse_netlist(args)
    elif args.command == "score-clusters":
        cmd_score_clusters(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
