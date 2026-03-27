"""
agent.py — LangGraph ReAct agent for MOSFET cluster optimisation.

Uses langgraph.prebuilt.create_react_agent with the four PDCMOS tools.
The agent runs a Thought-Action-Observation loop (max 15 steps) and
terminates when the model emits "Final Answer:" in its response.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

from datamodels import AgentState, Cluster
from knowledge import SYSTEM_PROMPT, build_user_prompt
from tools import ToolContext, build_tools

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_ITERATIONS = 15
TEMPERATURE = 0.1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FINAL_ANSWER_RE = re.compile(
    r"Final Answer\s*:\s*(\[.*?\])",
    re.IGNORECASE | re.DOTALL,
)


def _parse_final_answer(text: str) -> list[Cluster] | None:
    """Extract clusters from a 'Final Answer: [...]' message."""
    m = _FINAL_ANSWER_RE.search(text)
    if not m:
        return None
    try:
        raw: list[list[str]] = json.loads(m.group(1))
        return [Cluster(devices=c) for c in raw]
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _extract_text(message: Any) -> str:
    """Safely extract string content from a LangChain message object."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
        return " ".join(parts)
    return str(content)


# ---------------------------------------------------------------------------
# Agent runner
# ---------------------------------------------------------------------------

def run_agent(state: AgentState, verbose: bool = True) -> AgentState:
    """
    Run one pass of the ReAct agent against the current *state*.

    The agent:
      1. Receives a structured prompt as the first user message.
      2. Iteratively calls the four PDCMOS tools.
      3. Terminates on "Final Answer:" or after MAX_ITERATIONS steps.

    The returned *state* has `best_clusters` and `candidate_clusters`
    updated from the agent's tool context.

    Args:
        state: Current AgentState (mutated in-place and returned).
        verbose: Print ReAct trace to stdout.

    Returns:
        Updated AgentState.
    """
    # Build tool context and tools for this run
    ctx = ToolContext(mosfets=state.mosfets)
    # Start each iteration with a clean slate so the agent explores fresh clusters.
    # The previous best are communicated via the user prompt (build_user_prompt),
    # not via direct seeding — this avoids stale candidates accumulating.
    ctx.candidate_clusters = []
    ctx.best_score = state.best_score

    tools = build_tools(ctx)

    # Build the LLM (Groq)
    model = ChatGroq(
        model=DEFAULT_MODEL,
        temperature=TEMPERATURE,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )

    # Build user prompt
    user_prompt = build_user_prompt(
        cell_name=state.cell_name,
        mosfets=state.mosfets,
        layout=state.layout,
        routability_issues=state.routability_issues,
        previous_clusters=state.best_clusters if state.iteration > 0 else None,
        previous_score=state.best_score,
        iteration=state.iteration,
    )

    # Create the LangGraph ReAct agent
    agent = create_react_agent(
        model=model,
        tools=tools,
        prompt=SYSTEM_PROMPT,
    )

    # Prepare input messages
    input_messages = {"messages": [HumanMessage(content=user_prompt)]}

    # ------------------------------------------------------------------ #
    # Stream agent steps
    # ------------------------------------------------------------------ #
    final_clusters: list[Cluster] | None = None
    step_count = 0

    if verbose:
        print(f"\n{'='*60}")
        print(f" ReAct Agent — {state.cell_name} — Iteration {state.iteration + 1}")
        print(f"{'='*60}\n")

    for chunk in agent.stream(
        input_messages,
        config={"recursion_limit": MAX_ITERATIONS * 3},
        stream_mode="values",
    ):
        messages = chunk.get("messages", [])
        for msg in messages:
            text = _extract_text(msg)
            msg_type = type(msg).__name__

            if verbose and text.strip():
                label = {
                    "HumanMessage": "👤 User",
                    "AIMessage": "🤖 Agent",
                    "ToolMessage": "🔧 Tool",
                    "SystemMessage": "⚙️  System",
                }.get(msg_type, msg_type)
                print(f"[{label}]\n{text.strip()}\n")

            # Check for Final Answer in AI messages
            if msg_type == "AIMessage":
                step_count += 1
                parsed = _parse_final_answer(text)
                if parsed is not None:
                    final_clusters = parsed
                    if verbose:
                        print(
                            f"✅ Final Answer parsed: "
                            f"{[c.devices for c in final_clusters]}\n"
                        )
                    break

        if final_clusters is not None:
            break
        if step_count >= MAX_ITERATIONS:
            if verbose:
                print(f"⚠️  Max iterations ({MAX_ITERATIONS}) reached.")
            break

    # ------------------------------------------------------------------ #
    # Update state from tool context
    # ------------------------------------------------------------------ #
    state.candidate_clusters = ctx.candidate_clusters
    state.best_score = ctx.best_score

    if final_clusters:
        state.best_clusters = final_clusters
    elif ctx.best_clusters:
        # Fall back to whatever the agent saved via tool calls
        state.best_clusters = ctx.best_clusters
    elif ctx.candidate_clusters:
        state.best_clusters = ctx.candidate_clusters

    return state
