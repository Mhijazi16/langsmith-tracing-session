# AI Agents: Evals & Tracing — QA Intern Session

Six builds of the same agent: the **IZTech Valley company assistant**
(offices in Izmir, Istanbul and Ankara; product: ValleyCloud hosting).
Each file is a flat, top-to-bottom script you can read on a projector.
Build 0 works. The others each have one defect — worse tools, a missing
prompt line, a drifted schema — and most bugs **don't crash the exit
code**: you find them by reading LangSmith traces, the way QA finds bugs
in logs. Then we turn "looks fine" into a real test suite with evals.

## Setup

```bash
uv venv && source .venv/bin/activate        # or: python -m venv .venv
uv pip install -r requirements.txt          # or: pip install -r requirements.txt
cp .env.example .env                        # then fill in your two keys
```

You need two free accounts:
- **Ollama Cloud** key → https://ollama.com (Settings → API Keys)
- **LangSmith** key → https://smith.langchain.com (Settings → API Keys)

> **⚠️ DO A FULL TEST RUN THE NIGHT BEFORE.** Run every demo once so the
> LangSmith project already has traces (backup if the venue wifi dies), and
> so you know the model behaves. Demos 1 and 2 depend on model behavior —
> if the model is too smart and dodges the bug, rerun 2–3 times.

## Running

```bash
python cli.py             # show the menu
python cli.py run 0       # run a demo by id (0-4 or 'evals')
```

Every agent demo opens straight into an interactive chat (`chat.py`) —
you type the questions, the agent answers, and each turn appears as a new
trace in LangSmith. A dim `Try: ...` hint at the top reminds you of the
question that triggers each bug. Conversation history carries across
turns; errors (recursion limit, parse failures) print in red and the chat
keeps going. Type `q` to move on to the next demo.

## Session run-sheet

| # | File | The bug | What to show in the trace |
|---|------|---------|---------------------------|
| 0 | `agent_0_working.py` | none — the anatomy lesson | the whole recipe is 4 lines: `model` + `prompt` + `tools` → `create_agent`. Read the file top to bottom, comments are the slides |
| 1 | `agent_1_wrong_tool.py` | tool descriptions swapped | the model calls the *wrong* tool first (misled by its description), then recovers — the answer is right, but the trace shows a wasted call touching data it never needed. "Passing" ≠ correct |
| 2 | `agent_2_hallucination.py` | no "I don't know" instruction | tool returned *"No documents found"*, final answer is a confident invented policy. Fix live: add one line to the system prompt, rerun |
| 3 | `agent_3_parse_failure.py` | prompt/schema drift | this one crashes. Trace shows the model obeyed the prompt — the bug is ours, not the model's |
| 4 | `agent_4_loop.py` | no exit condition | the waterfall: same tool span 4-5× in a row, token count climbing. Cost is a quality attribute |
| 5 | `agent_5_slow.py` | one tool takes 8 seconds | the trace waterfall: total time looks bad, but ONE span owns almost all of it. Latency debugging = reading waterfalls |
| evals | `run_evals.py` | 1 of 4 cases fails by design | LangSmith → Datasets & Experiments: a pass/fail grid, just like a regression suite. Find the failing case, open its trace |

**Suggested arc (~45 min):** run 0 and walk through the code (10 min) → run
1, 2 and let interns find the bug in the trace themselves (15 min) → run 3, 4
quickly (10 min) → finish with evals: "this is your job, automated" (10 min).

## Talking points

- A trace is a **structured log of every model/tool step** — spans, inputs,
  outputs, latency, token cost. It's how you debug non-deterministic software.
- Exit code 0 means nothing here. Agents fail *silently* — wrong tool, made-up
  facts — and only the trace shows it.
- Evals = regression tests with fuzzy assertions. Dataset in, score out.
- Everything they know from QA transfers: expected vs. actual, repro steps,
  regression suites. Only the assertions got fuzzier.
