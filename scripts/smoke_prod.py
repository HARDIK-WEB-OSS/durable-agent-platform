"""Smoke test of the live deployment. Reads BASE_URL and TESTER_TOKEN from the environment.

    $env:BASE_URL = "https://<service>.onrender.com"; $env:TESTER_TOKEN = "<tester token>"
    uv run python scripts/smoke_prod.py          # one real run, at most 4 LLM turns
    uv run python scripts/smoke_prod.py --caps   # also uses up this tester's runs for today

The --caps runs have budget_usd 0, so they stop before any LLM call. They still count toward
the daily limits. The token is never printed.
"""

import argparse
import os
import sys
import time
import uuid
from typing import Any

import httpx

MAX_LLM_REQUESTS = 10
MAX_TURNS = 4
RUN_TIMEOUT_S = 300
MAX_CAP_RUNS = 6  # one more than the documented per-tester cap of 5
TERMINAL = ("succeeded", "failed", "cancelled")

failures: list[str] = []


def check(name: str, ok: bool, detail: object = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


def wait_for_run(http: httpx.Client, run_id: str, auth: dict[str, str]) -> dict[str, Any]:
    deadline = time.monotonic() + RUN_TIMEOUT_S
    while True:
        run: dict[str, Any] = http.get(f"/runs/{run_id}", headers=auth).raise_for_status().json()
        if run["status"] in TERMINAL or time.monotonic() > deadline:
            return run
        if run["llm_calls"] >= MAX_LLM_REQUESTS:
            http.post(f"/runs/{run_id}/cancel", headers=auth)
            return run
        time.sleep(3)


def check_public(http: httpx.Client) -> None:
    health = http.get("/health")
    check("/health ok", health.status_code == 200, health.text[:200])
    check("HSTS header set", "strict-transport-security" in health.headers)
    for page in ("/privacy", "/terms", "/docs", "/metrics"):
        check(f"{page} is 200", http.get(page).status_code == 200)


def check_auth(http: httpx.Client) -> None:
    url = f"/runs/{uuid.uuid4()}"
    check("no token gets 401", http.get(url).status_code == 401)
    wrong = {"Authorization": f"Bearer {uuid.uuid4().hex}"}
    check("wrong token gets 401", http.get(url, headers=wrong).status_code == 401)
    post = http.post("/runs", headers=wrong, json={"task": "x", "arm": "strong"})
    check("wrong token cannot create a run", post.status_code == 401)


def check_run(http: httpx.Client, auth: dict[str, str]) -> None:
    body = {
        "task": "What is 17 * 23 + 4?",
        "arm": "strong",
        "tools": ["calculator"],
        "max_turns": MAX_TURNS,
    }
    headers = {**auth, "Idempotency-Key": f"smoke-{uuid.uuid4()}"}
    created = http.post("/runs", headers=headers, json=body)
    check("create run", created.status_code == 201, created.text[:200])
    if created.status_code != 201:
        return
    run_id = created.json()["id"]
    replay = http.post("/runs", headers=headers, json=body)
    same = replay.status_code == 200 and replay.json()["id"] == run_id
    check("duplicate request returns the same run", same)
    run = wait_for_run(http, run_id, auth)
    answer = (run["result"] or {}).get("answer", "")
    check("run succeeded with 395", run["status"] == "succeeded" and "395" in answer, run)
    events = http.get(f"/runs/{run_id}/events", headers=auth).raise_for_status().json()
    check("events include llm.call", any(e["type"] == "llm.call" for e in events), len(events))
    print(f"LLM requests used: {run['llm_calls']} (limit {MAX_LLM_REQUESTS})")


def check_caps(http: httpx.Client, auth: dict[str, str]) -> None:
    body = {"task": "daily cap check", "arm": "strong", "budget_usd": 0}
    for n in range(1, MAX_CAP_RUNS + 1):
        reply = http.post("/runs", headers=auth, json=body)
        if reply.status_code != 201:
            check("daily cap gives 429", reply.status_code == 429, f"after {n - 1} more runs")
            return
    check("daily cap gives 429", False, f"{MAX_CAP_RUNS} extra runs were all accepted")


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test of the live deployment.")
    parser.add_argument("--caps", action="store_true", help="use up today's runs to see a 429")
    args = parser.parse_args()
    base_url, token = os.environ.get("BASE_URL", ""), os.environ.get("TESTER_TOKEN", "")
    if not base_url.startswith(("https://", "http://localhost", "http://127.0.0.1")) or not token:
        print("set BASE_URL (https://...) and TESTER_TOKEN first")
        return 2
    auth = {"Authorization": f"Bearer {token}"}
    # A sleeping free instance can take about a minute to answer the first request.
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=120) as http:
        check_public(http)
        check_auth(http)
        check_run(http, auth)
        if args.caps:
            check_caps(http, auth)
    print("RESULT:", f"FAIL ({len(failures)})" if failures else "PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
