# PDCMOS ReAct Agent 🤖⚡

An **AI-driven pipeline for Standard Cell Layout Optimization**, implemented as a ReAct (Reason + Act) agent. This project is inspired by the methodologies described in the 2024 IEEE paper on *PDCMOS (Predictive Design of CMOS)*. 

By leveraging Large Language Models (LLMs) via the Groq API (such as `openai/gpt-oss-120b`), this agent acts as an automated chip designer. It reads circuit descriptions, reasons about the connections, groups transistors intelligently, and reduces the physical footprint (area) of the logic gate while maintaining 100% routability.

---

## 🎯 What is the Goal?

In semiconductor chip design, a **"standard cell"** is a tiny reusable building block (like an AND, OR, or NOT gate). Each cell is made of tiny electronic switches called transistors:
- **PMOS**: The pull-up network (connected to VDD / power)
- **NMOS**: The pull-down network (connected to VSS / ground)

The primary goal of this project is to:
1. **READ** a circuit description representing a standard cell (SPICE netlist).
2. **ASK** an AI agent to figure out the most optimal way to **GROUP (cluster)** the transistors physically.
3. **PLACE** the grouped transistors closer together.
4. **REDUCE** the physical width (columns) of the cell, directly saving valuable silicon area on a chip.
5. **ENSURE** that all wires can still be properly connected (routability).

---

## 🧠 How the AI Agent Works (The ReAct Loop)

The AI agent uses the **ReAct (Reason + Act)** methodology via **LangGraph**. Instead of just guessing an answer, it thinks step-by-step, calls specific Python tools, observes the results, and refines its strategy.

The agent has access to four specific tools to interact with the circuit:

1. `getMOSFETsfromnet(nets)`: **"Which transistors are connected to this wire?"**
   *(e.g., The agent discovers that `NET3` connects 6 different NMOS transistors).*
2. `savepotentialcluster(cluster)`: **"I think these transistors should be placed next to each other."**
   *(Records a group of transistors as a candidate for placement).*
3. `clusterevaluator(clusters)`: **"How good is this group?"**
   *(Scores the group based on the PDCMOS formula. Higher is better).*
4. `getbestcluster()`: **"What is my best grouping so far?"**
   *(Retrieves the highest-scoring layout configuration).*

---

## 📐 The Physics: Clustering & Scoring

Why does grouping certain transistors save space?

Transistors that share the same **Diffusion Nets** (their "Drain" or "Source" wires) can literally be physically merged on the silicon. Merging these diffusion regions means you need less space between them.
Transistors that share the same **Gate Nets** (the "Input" wire that turns them on/off) save routing wire complexity when placed next to each other.

The `clusterevaluator` tool scores groups using the paper's formula:
`Score = (diffusion_pairs + shared_gate_nets) / total_transistors`
The AI's job is to chase the highest score to maximize area reduction.

---

## 🛠️ The Engine: Mock NVCell

This project includes a **Mock NVCell Engine**. In real life, NVCell is a heavy EDA (Electronic Design Automation) tool that places and routes chip layouts. 

Our mock engine:
1. Takes the AI's final `Final Answer: [["MP1", "MN1"], ["MP2", "MN2"]]`.
2. Physically rearranges the columns of the layout based on those clusters.
3. Calculates if the new layout causes any **Routability Issues** (e.g., wires crossing illegally).
4. Outputs the **Final Cell Width** (in columns).

---

## 📦 Inputs and Outputs

### Inputs
1. **SPICE Netlist (`.spice`)**: Text file describing the circuit. E.g., `oa333x1.spice`. It lists every transistor, its type, and the wires its Drain, Gate, and Source are connected to.
2. **Layout Blueprint (`_layout.json`)**: Describes the baseline, unoptimized placement of the transistors. Columns hold one PMOS on top and one NMOS on the bottom.

### Outputs
- **Result Summary (`results.json`)**: A full compilation of the initial width, final width, percentage of area reduced, routability status, best scoring clusters found by the AI, and a trace of the historical iterations.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+ 
- A [Groq API Key](https://console.groq.com/) for fast LLM inference.

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Devmangukiya/pdcmos-agent.git
   cd pdcmos-agent
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up the environment variables. Copy `.env.example` to `.env` (or create a new `.env` file) and securely add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-120b
   ```

---

## 💻 Command Line Interface (CLI) Usage

The project is driven entirely through a centralized CLI script: `main.py`.

### 1. Optimize a Layout (Run the AI)
Run the full AI optimization loop on a given netlist. The agent will analyze, propose clusters, score them, and let NVCell generate the new layout.

```bash
python main.py optimize \
    --netlist sample_data/oa333x1.spice \
    --initial-layout sample_data/oa333x1_layout.json \
    --target-cell OA333X1 \
    --iterations 3
```

**Available Flags:**
- `--netlist`, `-n`: Path to `.spice` netlist file.
- `--initial-layout`, `-l`: Path to starting `.json` layout.
- `--routability`, `-r`: (Optional) Initial routability report text file.
- `--target-cell`, `-c`: Name of the target cell.
- `--iterations`, `-i`: Total optimization iterations (default: `3`).
- `--model`, `-m`: Override `GROQ_MODEL` from your `.env`.
- `--no-verbose`: Suppress the live AI thought trace in the console.
- `--output`, `-o`: Output destination (default: `results/results.json`).

### 2. Parse a Netlist Manually
To easily view a parsed, human-readable table of all transistors and their pinouts from a netlist before running the AI:

```bash
python main.py parse-netlist sample_data/oa333x1.spice
```

### 3. Score Custom Clusters
Test specific hardware clustering configurations manually without invoking the LLM. Excellent for benchmarking the AI against human baseline logic.

```bash
python main.py score-clusters '[["MP2","MP3"],["MP4","MP5"]]' \
    --netlist sample_data/oa333x1.spice
```

---

## 📂 Project Structure

```text
pdcmos-agent/
├── main.py             # Main CLI Application entry point
├── agent.py            # LangGraph/LangChain ReAct Agent definition & prompts
├── tools.py            # The 4 specialized tools exposed to the LLM
├── mock_nvcell.py      # Simulator for physical layout and routability constraints
├── netlist_tools.py    # SPICE parsing, extraction, and graph mapping utilities
├── datamodels.py       # Pydantic typing models (AgentState, MOSFET, Cluster)
├── requirements.txt    # Python dependencies
├── sample_data/        # Benchmark standard cells (e.g., OA333X1, AOI333X1, MUX2X1)
└── results/            # Agent output directory (JSON reports)
```
