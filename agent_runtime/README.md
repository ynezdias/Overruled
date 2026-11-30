# Agent runtime: Overruled, Eventually

Owner: Sanjavan. Connects Tool D (how later majorities treated a dissent) to the
agent and website. For setup, commands and rules, see the [main README](../README.md).

| File | What it does |
|---|---|
| `precompute.py` | Runs Tool D ahead of time and saves the results in `data_pipeline/data/treatments.json`. Stops if the opinion files or AI model are missing, saves as it goes, and doesn't keep keyword guesses. |
| `influence.py` | Reads the saved results without running AI. Applies the date filter and hides AI labels without a matching quote. |
| `tests/` | Tests for the connection, agent, server and date filter, using made-up data and no AI model |

**Don't open `treatments.json` or `precompute`'s output until all three teammates
finish labeling.** They show the AI's answers.

The agent and server are in `data_pipeline/agent/`. For each dissent,
`influence.py` returns one status:
- `treated`: has a label we can show
- `unclear`: mentioned later, but has no label we can show
- `none_found`: no later reference found
- `not_ready`: Tool D isn't finished

`as_of` works by year: it hides that whole year and everything after it.
