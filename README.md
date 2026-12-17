# Durable Agent Platform with RL Router

[![ci](https://github.com/HARDIK-WEB-OSS/durable-agent-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/HARDIK-WEB-OSS/durable-agent-platform/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![fastapi](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![postgres](https://img.shields.io/badge/Postgres_16-pgvector-4169E1?logo=postgresql&logoColor=white)
![docker](https://img.shields.io/badge/Docker-sandboxed_tools-2496ED?logo=docker&logoColor=white)

Runs AI agents on long multi-step jobs and survives worker crashes without losing progress or
duplicating database effects. A router (logistic-regression classifier and contextual bandits) is
built to send each task to the cheapest LLM that can do it well; its benchmark is not finished.

**Live beta:** https://durable-agent-platform.onrender.com (invite only: runs need a tester
token; `/docs` for the API, `/privacy`, `/terms`).

## Status

| Part | Status |
|---|---|
| Durable engine, agent, tools, API, per-tester tokens, daily caps | built and tested |
| Model benchmark (train + val) | `cheap` and `mid` complete; `strong` complete except Spider |
| Router (classifier and bandits) | code built and unit-tested; not trained on the full results and not benchmarked |
| Final benchmark on the locked test split | not run |
| Live beta | `mid` (Gemini) and `strong` (Groq) models, `calculator` only: no router, `python_exec`, `sql_query` or `search_docs` |
| Web UI | one page at `/`: start a run and watch its saved steps |

## Highlights

| | |
|---|---|
| **Crash-safe execution** | 25 worker processes killed mid-run in the chaos test: every run finishes, 0 duplicated database effects |
| **Exactly-once database effects** | database effects commit with their idempotency key in one transaction. LLM calls and tool runs are at-least-once, recorded once |
| **Graded benchmark** | 240 train+val tasks (GSM8K, MBPP, Spider) per model, graded by code, never by an LLM |
| **Router code** (benchmark pending) | logistic-regression cascade and LinUCB / Thompson / epsilon-greedy bandits, with replay, IPS and doubly robust offline evaluation |
| **Sandboxed tools** | Python runs in a throwaway Docker container with no network, read-only filesystem and memory/CPU/process limits |
| **Production beta** | per-tester tokens, daily quotas, security headers, privacy and terms pages, feedback endpoint, CI with 7 jobs |

## Results (train + val, 80 tasks per dataset)

<!-- RESULTS:START -->
| Model | GSM8K (maths) | MBPP (code) | Spider (SQL) | List price per task |
|---|---|---|---|---|
| `cheap` qwen2.5 1.5B, local | 16.2% | 1.2% | 8.8% | $0 (modeled $0.00003-0.00006) |
| `mid` qwen2.5 3B, local | 48.8% | 51.2% | 52.5% | $0 (modeled $0.00005-0.00006) |
| `strong` gpt-oss-120b, Groq | 96.2% | 85.0% | pending | $0.00017 (free tier: paid $0) |

```mermaid
xychart-beta
    title "Accuracy by model (train + val)"
    x-axis ["GSM8K cheap", "GSM8K mid", "GSM8K strong", "MBPP cheap", "MBPP mid", "MBPP strong", "Spider cheap", "Spider mid"]
    y-axis "accuracy %" 0 --> 100
    bar [16.2, 48.8, 96.2, 1.2, 51.2, 85.0, 8.8, 52.5]
```

The strong model's Spider run and the router benchmark (classifier and bandits against the
fixed-model baselines, then the locked test split) are not finished; they are limited by Groq's
free daily quota. An early look at partial data: the strong model costs only ~3.6x the cheap one per task,
so at a low cost weight (lambda <= 0.3) every router learns "always use strong"; routing pays
off only when cost is weighted heavily (lambda = 1.0). This section will show the final numbers.
<!-- RESULTS:END -->

## Architecture

```mermaid
flowchart LR
    client([client]) -->|POST /runs + bearer token| api[FastAPI]
    api -->|insert run + first step| pg[(Postgres + pgvector)]
    subgraph workers[worker processes]
        w1[worker] --- w2[worker]
    end
    pg -->|claim step: SKIP LOCKED + lease| workers
    workers -->|heartbeat, fenced commit,<br/>next step| pg
    workers -->|agent.route| router{{router policy}}
    workers -->|agent.think| llm[LLM arms:<br/>cheap / mid local Ollama,<br/>strong Groq]
    workers -->|agent.act| tools[tools: calculator,<br/>sql_query, search_docs,<br/>python_exec sandbox]
    api -->|GET /metrics| prom([Prometheus])
```

A run is a chain of durable steps in Postgres. Workers claim steps with `FOR UPDATE SKIP
LOCKED`, hold a lease they renew by heartbeat, and commit results fenced by
`(worker, attempt)`, so a worker that lost its lease cannot overwrite the result of the worker
that took over. An agent run is `agent.route` (only for arm `auto`) -> `agent.think` ->
`agent.act` -> `agent.think` ... with one LLM call or one tool call per step.

### What happens when a worker dies

```mermaid
sequenceDiagram
    participant A as worker A
    participant DB as Postgres
    participant B as worker B
    A->>DB: claim step 5 (SKIP LOCKED, lease 30 s, attempt 1)
    A->>A: call LLM / tool
    Note over A: killed (process.kill)
    Note over DB: lease expires, no heartbeat
    B->>DB: claim step 5 again (attempt 2)
    B->>DB: stored result for this idempotency key?
    DB-->>B: yes: reuse it, no second side effect
    B->>DB: commit result, fenced by (worker B, attempt 2)
    A--xDB: a late commit from attempt 1 is rejected
```

### Run and step states

Allowed transitions are enforced twice: in code and by database triggers.

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running: worker claims a step
    running --> succeeded: final answer
    running --> failed: step dead-lettered, budget, turn or time limit
    pending --> cancelled: POST /runs/{id}/cancel
    running --> cancelled: POST /runs/{id}/cancel
    succeeded --> [*]
    failed --> [*]
    cancelled --> [*]
```

### How a task picks a model

```mermaid
flowchart TD
    t[task text] --> f[features: family, length, keywords,<br/>embedding reduced with PCA]
    f --> p{policy}
    p -->|classifier| c1{"P(cheap passes) >= t_cheap?"}
    c1 -->|yes| cheap[cheap]
    c1 -->|no| c2{"P(mid passes) >= t_mid?"}
    c2 -->|yes| mid[mid]
    c2 -->|no| strong[strong]
    p -->|LinUCB / Thompson / epsilon-greedy| b[score each arm, pick best,<br/>log propensity]
    b --> cheap & mid & strong
```

## Durability guarantees

Stated exactly:

- **Execution is at-least-once.** A step can run more than once if its worker dies or loses its
  lease. Its result is committed at most once (fenced).
- **Database effects are applied exactly once.** `ctx.once` commits the effect and its
  idempotency key in one transaction.
- **External effects (LLM calls, tool runs) are at-least-once, recorded once.** `ctx.external`
  stores the result under an idempotency key, and a retried step reuses it. The call itself
  repeats only if the worker dies between the call returning and its result committing. Every
  real LLM call is logged, including such a repeat, so cost totals stay honest.
- Status changes are checked twice: in code and by database triggers that reject illegal
  transitions.

The chaos test (`tests/chaos`) kills real worker processes with `process.kill` in the middle of
runs and checks that every run finishes and no database effect is duplicated.

### Crash demo

```powershell
uv run python scripts/crash_demo.py
```

The script submits a 20-step run, starts two worker processes, hard-kills (`process.kill`) the
one that holds a step's lease after 5 steps are done, and prints every step's attempts and
side effects. The surviving worker reclaims the expired lease and finishes the run; the report
ends with `side-effect rows: 20 / 20   duplicates: 0` and `RESULT: PASS`.

## Run locally in 3 commands

```powershell
Copy-Item .env.example .env          # set POSTGRES_PASSWORD (and STRONG_* for the hosted arm)
docker compose --profile app up -d --build
Invoke-RestMethod -Method Post http://localhost:8000/runs -ContentType "application/json" -Body '{"task": "What is 17 * 23 + 4?", "arm": "mid", "tools": ["calculator"]}'
```

This starts Postgres, runs the migrations, and starts the API on port 8000 and one worker. The
containers use Ollama on the host (`ollama pull qwen2.5:3b`). For development without
containers: `docker compose up -d`, `uv run alembic upgrade head`,
`uv run python -m dap.engine.worker`, and
`uv run uvicorn dap.api.main:create_app --factory`.

Tests, in pieces:

```powershell
uv run pytest tests/unit
uv run pytest tests/integration -m "integration and not docker"
uv run pytest tests/integration/test_sandbox.py -m docker
uv run pytest tests/chaos -m chaos
```

## LLM arms

The router chooses between three arms. Model strings use LiteLLM's `<provider>/<model>` format
and are set in `.env`.

| Arm      | Default model              | Runs on                 | Paid cost (`cost_usd`) | Shadow cost basis |
|----------|----------------------------|-------------------------|------------------------|-------------------|
| `cheap`  | `ollama_chat/qwen2.5:1.5b` | local Ollama            | $0                     | modeled           |
| `mid`    | `ollama_chat/qwen2.5:3b`   | local Ollama            | $0                     | modeled           |
| `strong` | none: you choose           | hosted API via LiteLLM  | provider's price       | listed            |

Set up the local arms:

```powershell
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
```

Set up the strong arm in `.env`: pick a provider, then set `STRONG_MODEL` (for example
`groq/<model>` or `together_ai/<model>`) and `STRONG_API_KEY`.

### How cost is counted

Every LLM call is stored as an `llm.call` event with `cost_usd`, `shadow_cost_usd` and
`price_basis`. `price_basis` tells you where the shadow price comes from:

- **listed**: the provider's list price, from LiteLLM's bundled price table. This is what the
  hosted strong arm is charged.
- **override**: a price you set in `LLM_PRICE_OVERRIDES` as `[input, output]` USD per 1M tokens.
- **modeled**: a local model. Its shadow price is an assumption, not a market price. It is the
  anchor's list price (`LLM_SHADOW_ANCHOR`, Qwen2.5-7B on DeepInfra) times
  `params / 7`. Cost-saving results that involve local arms depend on this assumption and are
  labelled as modeled.

LiteLLM's table is bundled with the installed version and can go out of date. Compare the price
that `scripts/llm_smoke.py` prints with the provider's pricing page. If they differ, put the
current price in `LLM_PRICE_OVERRIDES`.

Prices are checked at startup, before any paid call. Startup fails if a hosted model has no
price, is priced at $0 without an explicit override, or if an override is negative or not a
number. A paid response is therefore never thrown away because its cost could not be computed.

### Rate limiting

Hosted arms are limited on the client to `LLM_HOSTED_RPM` requests per minute (default 30),
spaced evenly with no bursts. Every retry counts as a request. The wait shows up in `wall_s`, not
in `latency_s`. The limit applies per process, so N worker processes can send up to
N x `LLM_HOSTED_RPM`. Set it to the provider's limit divided by the number of workers. Local arms
are not limited because Ollama already runs one request at a time. If the provider still answers
with HTTP 429, the call is retried with backoff.

### Smoke test

```powershell
uv run python scripts/llm_smoke.py               # local arms only, spends nothing
uv run python scripts/llm_smoke.py --allow-paid  # also calls the hosted arm
```

Each arm is asked a small math question twice (`cold`, then `warm`) and must reply with
schema-valid JSON. Before any call, the script prints the hosted arm's price per 1M tokens and a
worst-case cost for the run. Without `--allow-paid` the hosted arm is not called and is reported
as `NOT RUN`. The script exits 0 only when all three arms pass.

## Agent

`src/dap/agent/` runs a ReAct-style agent on the durable engine. **Each LLM call and each tool
call is its own step**:

```
agent.think (turn 1) -> agent.act (turn 1) -> agent.think (turn 2) -> ... -> final_answer
```

The model replies with one JSON object, `{"thought", "tool", "tool_input"}`. The transcript is
never stored as a whole; it is rebuilt from the outputs of the run's committed steps, so a step
retried on another worker sees exactly the history committed before it.

### What survives a crash

| Effect | Guarantee | How |
|---|---|---|
| Writes to our own tables (`ctx.once`) | exactly once | effect and idempotency key commit in one transaction |
| LLM calls and tool runs (`ctx.external`) | at least once, **recorded once** | result is stored under an idempotency key; a retried step reuses it |

An LLM call or tool run repeats only if the worker dies in the gap between the call returning
and its result committing. While an external call runs, no DB connection or transaction is
held. Every real LLM call is logged as an `llm.call` event, including one that a
crash forces us to repeat, so cost totals stay honest.

### Limits

Checked before every LLM turn. Hitting one fails the run, with the reason as its error:

- `AGENT_MAX_STEPS` turns (a run can override this with `max_turns`)
- `AGENT_TIMEOUT_SECONDS` of wall-clock time since the run was created
- the run's `budget_usd`, compared with the paid cost of its `llm.call` events (a turn already
  in flight can overshoot by one call)
- the local model's context window: a transcript that no longer fits stops the run instead of
  being silently cut

### Tools

| Tool | Input | Safety |
|---|---|---|
| `calculator` | arithmetic expression | parsed with `ast`; only numbers, operators and a fixed list of math functions; exponent and result size capped |
| `python_exec` | Python script | hardened Docker container (see below) |
| `sql_query` | one SQLite `SELECT` | file opened `mode=ro` + `PRAGMA query_only` + an authorizer that allows only reads (no ATTACH, PRAGMA or DDL); one statement; 5 s timeout; 50-row cap; the file must be inside `SQL_DATA_DIR` |
| `search_docs` | search query | pgvector cosine search over `documents`; results are wrapped as `<document>` data |

**Prompt injection.** Tool output reaches the model inside an `<observation>` block marked as
data, and the system prompt tells the model never to follow instructions found there. A
document cannot close the block early. This lowers the risk; it does not remove it, because
small models do not always obey. The real protection is that no tool can change anything
outside its sandbox: SQL is read-only and Python has no network.

### python_exec sandbox

Each call runs in a fresh container that is thrown away afterwards:

```
docker run --rm -i --network none --read-only --tmpfs /tmp:rw,nosuid,nodev,size=64m
  --memory 256m --memory-swap 256m --cpus 1 --pids-limit 64 --cap-drop ALL
  --security-opt no-new-privileges --user 65534:65534
  python:3.11-slim@sha256:07d48240...  python -I -
```

The code goes in on stdin, so nothing from the host is mounted. A wall-clock timeout
(`SANDBOX_TIMEOUT_SECONDS`) removes the container by name, not just the `docker` process.
Output is capped while it is being read. The image is pinned by digest, and the worker refuses
to start if the image is missing. `tests/integration/test_sandbox.py` runs the real container
and proves that:

- network access fails
- writing outside `/tmp` fails
- the process runs as uid 65534 with no capabilities
- the timeout kills the container
- the memory and process limits hold
- runaway output is cut off

**Hosts without Docker** (for example the deployed demo): set `PYTHON_EXEC_ENABLED=false`.
`python_exec` is then not offered to the model at all, and tasks that need it will do worse or
fail. Say so wherever results from that host are shown.

### Setup and demo

```powershell
docker pull python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
ollama pull nomic-embed-text
uv run alembic upgrade head
uv run python scripts/ingest_docs.py README.md
uv run python scripts/agent_demo.py "What is 17 * 23 + 4?" --arm mid --tools calculator
```

`nomic-embed-text` is used with its task prefixes: `search_document: ` when documents are
ingested and `search_query: ` for queries. `agent_demo.py` refuses hosted (paid) arms unless
you pass `--allow-paid`.

## Benchmark tasks

300 tasks, 100 from each of three public datasets, chosen once with seed 2026 and split 60/20/20
into train, val and test within each dataset:

| Dataset | Source | Licence | Tools the agent gets | Grader |
|---|---|---|---|---|
| GSM8K (test) | [openai/grade-school-math](https://github.com/openai/grade-school-math) | MIT | `calculator`, `python_exec` | exact numeric match of the last number in the answer |
| MBPP (sanitized) | [google-research/mbpp](https://github.com/google-research/google-research/tree/master/mbpp) | CC BY 4.0 | `python_exec` | the answer's code plus the dataset's asserts run in the Docker sandbox |
| Spider 1.0 (dev) | [yale-lily.github.io/spider](https://yale-lily.github.io/spider) | CC BY-SA 4.0 | `sql_query` | execution match: predicted and gold SQL run read-only, results compared |

**No LLM grades anything.** Details:

- The MBPP grader prints a random per-run marker after the asserts, so code that exits early or
  prints a fake "passed" line fails.
- Spider results are compared as multisets, or as lists when the gold query has `ORDER BY`. The
  column order may differ, and floats are compared to 6 decimals.
- A task was kept only if its own gold answer passes its grader. 3 Spider questions whose gold
  query returns nothing were skipped, so an empty result can't match by accident.

The split is stored in `src/dap/evals/tasks/split_v1.json`, which is committed. It holds task ids,
splits, the seed, and each source file's URL, licence and SHA-256 hash. The raw data is not
committed. Loading refuses to run if a raw file's hash differs, and the seed script refuses to
overwrite the manifest.

**The test split is reserved for the final benchmark.** The harness refuses it unless you pass
`--final-test`.

Known limitation: Spider databases are shared across splits (the split is by question), so the
router sees test-time databases during training.

### Setup

```powershell
# raw files go in data/raw (git-ignored)
New-Item -ItemType Directory -Force data\raw\gsm8k, data\raw\mbpp | Out-Null
Invoke-WebRequest "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl" -OutFile data\raw\gsm8k\test.jsonl
Invoke-WebRequest "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json" -OutFile data\raw\mbpp\sanitized-mbpp.json
# Spider: download the dataset zip from https://yale-lily.github.io/spider and put
# dev.json, tables.json and database/<db>/<db>.sqlite under data\raw\spider
```

Then copy the Spider databases into `SQL_DATA_DIR`. The split is not regenerated; it already
exists:

```powershell
uv run python -c "from pathlib import Path; from dap.evals.split import install_spider_databases as i; i(Path('data/raw'), Path('data/sql'))"
```

### Running the evaluation

```powershell
uv run python scripts/run_eval.py --arms mid --limit 2               # smoke test, 2 tasks per dataset
uv run python scripts/run_eval.py --arms cheap mid                   # train + val on the local arms
uv run python scripts/run_eval.py --arms strong --allow-paid         # hosted arm
uv run python scripts/run_eval.py --arms strong --allow-paid --retry-errors
uv run python scripts/run_eval.py --summary
```

Results go to the `eval_results` table, one row per (task, arm), including tokens, paid and
shadow cost, LLM and tool time, and turns. You can stop and restart at any time:
- finished pairs are skipped
- runs still in flight are resumed (they are durable)
- infrastructure failures, such as a provider's daily limit, are recorded as `error`, not as
  wrong answers; they are left out of accuracy and retried with `--retry-errors`

An arm stops taking new tasks after 5 errors in a row.

Keep `--concurrency 1` for local arms: Ollama answers one request at a time, so queueing inside
it would be counted as model latency.

`python_exec` echoes the value of a script's final bare expression, as a notebook does. Small
models often end with `total` instead of `print(total)`. Only the agent's tool does this; graders
run submitted code exactly as written.

## How the router works

The router picks one arm per task, before the agent's first LLM call. Its training data is
the full-information eval: every arm ran every train and val task, so the router is trained and
compared on what each arm actually did.

**Reward.** `reward = grader score (0/1) - lambda * cost / cost_ref`, where `cost_ref` is the
always-strong arm's mean cost per task on train. Results are reported for
lambda in {0.1, 0.3, 1.0}; 0.3 is the headline setting.

**Features** (`router/features.py`): family one-hot, question length, word and number counts,
and counts of math, code and SQL keywords, plus a `nomic-embed-text` embedding of the question
(`classification: ` prefix), reduced with PCA. Scaling and PCA live inside the sklearn pipeline,
so they are fit only on training rows, and only on the training folds during CV.

**Classifier router** (`router/classifier.py`). Two logistic regressions predict P(cheap
passes) and P(mid passes). The cascade sends a task to cheap if P(cheap) >= t_cheap, else to mid
if P(mid) >= t_mid, else to strong. The feature set and C are chosen by 5-fold stratified CV AUC
on train; calibration is checked on the out-of-fold predictions. The thresholds are tuned on val.

**Bandits** (`router/bandits.py`, NumPy only). Epsilon-greedy, LinUCB and linear Thompson
sampling, each with a ridge model per arm: `A += x x^T`, `b += r x`, `theta = solve(A, b)`.
LinUCB scores `theta.x + alpha * sqrt(x^T A^-1 x)`, computed with `solve`, never `inv`.
Thompson draws `theta + v * solve(L^T, z)` with `A = L L^T`. Every decision returns its
propensity: epsilon-greedy's exact probability, 1 for LinUCB, and a 200-draw Monte Carlo
estimate for Thompson.

**Baselines** (`router/baselines.py`): always-cheap, always-mid, always-strong, uniform random,
and a family rule (each family's best arm by mean reward on train).

**Offline evaluation** (`router/offline_eval.py`).
- *Replay*: a bandit sees the train tasks as a stream (shuffled per seed), then the evaluation
  tasks, and only ever observes the reward of the arm it picked. It is scored on the evaluation
  part, averaged over 20 seeds, and regret is measured against the best arm for each task.
- *IPS and doubly robust*: estimate a policy's value from logs of a different, randomized
  policy that saw one arm per task. They are checked against the true value on 200 simulated
  uniform-random logs; the DR reward model is fit on train-task logs only.

**Protocol.** Everything is fit on train and chosen on val, then frozen
(`frozen_v1.json`) before the test split is touched. The test split is evaluated
exactly once, after that freeze.

**At runtime.** Submit a run with `"arm": "auto"` and set `ROUTER_POLICY` (cheap, mid, strong,
uniform, classifier or linucb). One durable `agent.route` step makes the decision. The decision
is recorded once, so a retried step cannot re-draw a random choice, and it is written to
`router_decisions` with its policy, arm, propensity and context. The `uniform` policy exists to
collect clean logs for IPS/DR.

Reproduce every table and plot:

```powershell
uv run python scripts/run_benchmark.py                             # val stage: tune and freeze
uv run python scripts/run_benchmark.py --stage test --final-test   # test stage: frozen choices
```

## API

`uv run uvicorn dap.api.main:create_app --factory --port 8000`

| Method | Path | |
|---|---|---|
| POST | `/runs` | `{"task", "arm": cheap/mid/strong/auto, "tools"?, "sql_db"?, "budget_usd"?, "max_turns"?}`. The `Idempotency-Key` header returns the run it first created, even under concurrent retries. |
| GET | `/runs/{id}` | status, result, error, LLM calls and cost |
| GET | `/runs/{id}/events` | the run's append-only event log |
| POST | `/runs/{id}/cancel` | pending/running -> cancelled; a step already running finishes, nothing new is claimed |
| POST | `/feedback` | `{"message", "run_id"?}`: tester feedback, stored with the tester id |
| GET | `/options` | the models this token can use and its daily run cap; does not use up a run |
| GET | `/` | web page: start a run, watch its steps, cancel it, send feedback (public; runs need a token) |
| GET | `/about`, `/privacy`, `/terms` | plain-text about page ("not advice" notice), privacy notice, terms (public) |
| GET | `/health` | database check |
| GET | `/metrics` | Prometheus: `dap_runs{status}`, `dap_step_retries_total`, `dap_llm_calls_total{arm}`, `dap_llm_cost_usd_total{arm,basis}`, `dap_router_decisions_total{policy,arm}` |

Auth: `API_TOKEN` is the operator token (sees every run); `API_TOKENS` holds one token per
tester (`{"t01": "<token>"}`), and a tester only sees their own runs (others get 404). With no
token set the API is open, for local development only: `APP_ENV=production` refuses to start
without tester tokens, daily run caps (`RUNS_PER_TESTER_PER_DAY`, `RUNS_PER_DAY_TOTAL`, HTTP
429 when used up) and a real database password. Metrics are read from the database at scrape
time, so they are consistent across worker processes. Logs carry run ids and status codes, not
task text, model output or client IPs (the access log is off).

## Deploy

The image runs the API and one worker in a single process (`EMBEDDED_WORKER=true`), which
fits a 512 MB free instance (328 MB peak measured). The live beta runs on Render (Docker web
service, health check `/health`) with Neon Postgres (`POSTGRES_SSL=true`) and the hosted
mid and strong arms (`LOCAL_ARMS_ENABLED=false`, `PYTHON_EXEC_ENABLED=false`). Every setting is
listed in `.env.example`; `deploy/start.sh` applies the migrations on startup.

After a deploy, check it with a tester token (at most 10 LLM requests; `--caps` also uses up that
tester's runs for the day to confirm the HTTP 429):

```powershell
$env:BASE_URL = "https://<your-service>.onrender.com"; $env:TESTER_TOKEN = "<tester token>"
uv run python scripts/smoke_prod.py
```

## Data and licenses

The MIT license covers the code in this repository only, not the benchmark datasets. No dataset
text is committed: `src/dap/evals/tasks/split_v1.json` holds task ids, split names, source URLs
and SHA-256 hashes. The datasets you download stay under their original licenses:

- **GSM8K**: Cobbe et al. 2021, *Training Verifiers to Solve Math Word Problems*.
  [Source](https://github.com/openai/grade-school-math), MIT.
- **MBPP** (sanitized): Austin et al. 2021, *Program Synthesis with Large Language Models*.
  [Source](https://github.com/google-research/google-research/tree/master/mbpp),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Spider 1.0**: Yu et al. 2018, *Spider: A Large-Scale Human-Labeled Dataset for Complex and
  Cross-Domain Semantic Parsing and Text-to-SQL Task*.
  [Source](https://yale-lily.github.io/spider),
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). If you share adapted Spider
  data, share it under the same license.

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 Hardik Agarwal.
