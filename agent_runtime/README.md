# Agent runtime: Overruled, Eventually

Owner: Sanjavan. Status: **research and design**, no code yet.

This part builds the agent itself: the loop that plans the research, calls the
tools, enforces the "no peeking at the future" rule, and serves the app. It
sits on top of the data pipeline (`data_pipeline/`, Akshara) and the ML
components (Ynez).

```
question or case  ->  research agent (LLM + plan)  ->  tools A-D  ->  evidence-backed report
                                   ^                       |
                                   +------ date gate ------+
```

## 1. Agent framework

| Option | Fit for us |
|---|---|
| **LangGraph** (recommended) | The agent is an explicit graph of steps with shared state, so the tool loop, retries and a final "check your work" step are easy to see and test. Supports checkpointing and tracing. Already named on our slides. |
| OpenAI Agents SDK | Simple, but built around OpenAI models. |
| Pydantic AI | Clean, typed tool definitions. A good fallback if LangGraph feels heavy. |
| smolagents | The agent writes Python to call tools. Flexible, but harder to restrict, which matters for the date gate. |
| Plain tool-calling loop | No dependency. Fine for a first prototype; we would rebuild what LangGraph gives us. |

**Decision for now:** LangGraph, with every tool as a plain Python function so
we can swap frameworks later without rewriting the tools.

## 2. Which LLM

Keep the model **swappable** behind one config value, so we can compare models
in the evaluation.

- **Development:** a local model through Ollama (free, no API key, runs on a laptop).
- **Final runs:** a stronger API model (Claude or GPT) for the reported results.
- Opinions can run to dozens of pages, so tools return **short extracts**,
  never whole opinions, to the LLM.

## 3. Tools and the data behind them

Every tool reads Akshara's CSVs (`data_pipeline/data/`). Columns below are from
the pipeline scripts.

| Tool | What it returns | Data |
|---|---|---|
| A. Dissent analysis | The dissent's main arguments, as text extracts | `opinions_split.csv`, `opinions_older_split.csv` (`kind`, `author`, `text`, `decision_date`) |
| B. Judicial analysis | Each justice's past votes and dissent rate on similar cases | `votes_clean.csv` (`judge`, `voted_for`, `dissented`); Martin-Quinn scores if added |
| C. Opposing-side analysis | The other side's main arguments from the hearing | `utterances.csv` (`speaker_type`, `lawyer_side`, `text`) |
| D. Historical influence | Later majority citations of a dissent, with agree/disagree cues | `vindication_hits.csv`, `dissent_labels.csv` |
| search_precedent | Related opinions for a question | BM25 + embeddings over opinion text |

## 4. The date gate (no peeking at the future)

The most important rule in the system, and it lives here, not inside each tool.

- Every tool call carries an `as_of` date. The gate drops anything dated on or
  after it before the tool sees the data.
- When **predicting** a case, `as_of` is the hearing date, and the case's own
  votes and opinions are hidden too (they are the answer).
- When **explaining** a decided case, later documents are allowed, but only the
  influence tool (D) may use them.
- Every tool response records which dates it used, so a test can prove nothing
  leaked.

## 5. Retrieval and app

- Keyword search: `bm25s` (fast BM25). Also our BM25 baseline.
- Semantic search: `sentence-transformers` embeddings in a FAISS index.
- App: Streamlit. Pick a case or type a question, see the report with its
  sources and a timeline.

## 6. Open questions

1. **Exact dates per case.** `cases_clean.csv`, `votes_clean.csv` and
   `utterances.csv` only have `year`. The date gate needs the hearing date and
   the decision date for each case. (Akshara)
2. **Data sharing.** `data/` is not in git. Shared Drive folder, or does
   everyone run `run_all.sh`? (Akshara)
3. **Tool output format.** Agree one JSON shape per tool before anyone builds
   on it, so the ML parts plug in cleanly. (Ynez)
4. Which LLM for final results, given cost.

## 7. Next steps

1. Write the tool interfaces (inputs, outputs, `as_of`) with placeholder data.
2. Build the date gate with tests that try to leak future data.
3. A first LangGraph loop that runs end to end on placeholder tools.
4. Swap in real data, then Ynez's models.
