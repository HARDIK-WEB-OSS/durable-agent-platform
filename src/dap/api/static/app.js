"use strict";
// Server and model text is only ever written with textContent, never as HTML.

const $ = (id) => document.getElementById(id);
const TOKEN_KEY = "dap-token";
const POLL_MS = 1500;
const RETRY_MS = 5000;
const ACTIVE = ["pending", "running"];

// A real run from the live beta, shown until the visitor starts their own.
const EXAMPLE = {
  run: { status: "succeeded", result: { answer: "395" }, llm_calls: 4, cost_usd: 0.0005593,
    created_at: "2026-12-17T18:48:01.750Z", updated_at: "2026-12-17T18:48:47.838Z" },
  events: [
    { type: "run.created", payload: { task: "What is 17 * 23 + 4?" }, created_at: "2026-12-17T18:48:01.750Z" },
    { type: "llm.call", payload: { ok: true, calls: 2, model: "gemini/gemini-3.5-flash-lite", wall_s: 16.72, latency_s: 1.72,
      content: '{"tool_input":"17 * 23 + 4","thought":"Calculate 17 * 23 + 4","tool":"calculator"}' }, created_at: "2026-12-17T18:48:18.726Z" },
    { type: "tool.call", payload: { ok: true, tool: "calculator", latency_s: 0.0001 }, created_at: "2026-12-17T18:48:18.886Z" },
    { type: "llm.call", payload: { ok: true, calls: 2, model: "gemini/gemini-3.5-flash-lite", wall_s: 28.73, latency_s: 0.81,
      content: '{"tool_input":"395","thought":"The result of 17 * 23 + 4 is 395.","tool":"final_answer"}' }, created_at: "2026-12-17T18:48:47.815Z" },
    { type: "run.succeeded", payload: {}, created_at: "2026-12-17T18:48:47.838Z" },
  ],
};

let token = sessionStorage.getItem(TOKEN_KEY) || "";
let watching = null; // { id, timer, shown, lastAt, started, steps }
let pendingKey = null; // { body, key }: a retry after a lost reply must not start a second run

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(path, options = {}) {
  const headers = { ...options.headers };
  if (token) headers.Authorization = `Bearer ${token}`;
  if (options.body) headers["Content-Type"] = "application/json";
  let reply;
  try {
    reply = await fetch(path, { ...options, headers });
  } catch {
    throw new ApiError(0, "Can't reach the server. Check your connection and try again.");
  }
  const data = await reply.json().catch(() => null);
  if (reply.ok && data !== null) return data;
  const detail = data && data.detail;
  let message = `The server replied with an error (${reply.status}). Try again in a minute.`;
  if (typeof detail === "string") message = detail[0].toUpperCase() + detail.slice(1) + ".";
  else if (Array.isArray(detail) && detail[0]) message = detail[0].msg;
  throw new ApiError(reply.status, message);
}

function problem(message) {
  $("problem").textContent = message || "";
  $("problem").hidden = !message;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function seconds(s) {
  if (s < 0.1) return "under 0.1 s";
  if (s < 10) return `${s.toFixed(1)} s`;
  if (s < 90) return `${Math.round(s)} s`;
  return `${Math.round(s / 60)} min`;
}

// ---- signing in ----

function describeModel(model) {
  if (!model) return ["Automatic", "The router picks a model for each task."];
  const [provider, ...rest] = model.split("/");
  const name = rest[rest.length - 1] || model;
  if (provider === "gemini") {
    return [name, "Your task goes to Google. On its free tier, Google may use the text to improve its products, and human reviewers may read it."];
  }
  if (provider === "groq") return [name, "Your task goes to Groq."];
  if (provider.startsWith("ollama")) return [name, "Runs next to this server. Your task goes to no other company."];
  return [name, `Your task goes to ${provider}.`];
}

function showTaskForm(options) {
  const box = $("models");
  box.replaceChildren();
  const preferred = options.arms.find((a) => a.name === "strong") || options.arms[0];
  for (const arm of options.arms) {
    const [name, note] = describeModel(arm.model);
    const label = el("label", "model");
    const input = el("input");
    input.type = "radio";
    input.name = "arm";
    input.value = arm.name;
    input.required = true;
    input.checked = arm === preferred;
    const words = el("span");
    words.append(el("b", "", name), el("span", "help", note));
    label.append(input, words);
    box.append(label);
  }
  const n = options.runs_per_day;
  $("limit").textContent = n ? `You can start ${n} ${n === 1 ? "run" : "runs"} a day. The count resets at 00:00 UTC.` : "";
  $("forget").hidden = !token;
  $("token-form").hidden = true;
  $("task-form").hidden = false;
}

function signOut(message) {
  token = "";
  sessionStorage.removeItem(TOKEN_KEY);
  stopWatching();
  $("task-form").hidden = true;
  $("token-form").hidden = false;
  problem(message);
}

async function connect() {
  try {
    showTaskForm(await api("/options"));
    problem("");
    openFromAddress();
  } catch (err) {
    if (err.status === 401) {
      const hadToken = Boolean(token);
      signOut(hadToken ? "That token was not accepted. Check it and try again." : "");
    } else {
      $("token-form").hidden = false;
      problem(err.message);
    }
  }
}

// ---- the track ----

function readAction(content) {
  try {
    const action = JSON.parse(content);
    return action && typeof action === "object" ? action : {};
  } catch {
    return {};
  }
}

function describeEvent(event, steps) {
  const p = event.payload || {};
  if (event.type === "run.created") return { title: "Task saved" };
  if (event.type === "step.running") {
    const again = steps.has(event.step_id);
    steps.add(event.step_id);
    return again ? { title: "Picked up again from the last saved step", kind: "resumed" } : null;
  }
  if (event.type === "step.dead_letter") return { title: "This step failed too many times", kind: "bad" };
  if (event.type === "llm.call") {
    if (!p.ok) return { title: "The model did not give a usable reply", detail: p.error_type, kind: "bad" };
    const action = readAction(p.content);
    const final = action.tool === "final_answer";
    const waited = p.wall_s - p.latency_s;
    let detail = `${(p.model || "").split("/").pop()} replied in ${seconds(p.latency_s)}`;
    if (waited >= 1) detail += `, after ${seconds(waited)} of waiting and retries`;
    let title = "The model replied";
    if (final) title = "Worked out the answer";
    else if (action.tool) title = `Decided to use ${action.tool}`;
    return { title, text: action.thought, input: final ? "" : action.tool_input, detail };
  }
  if (event.type === "tool.call") {
    return p.ok
      ? { title: `Ran ${p.tool}`, detail: `Took ${seconds(p.latency_s)}` }
      : { title: `${p.tool} returned an error`, detail: "The agent sees the error and decides what to do next.", kind: "bad" };
  }
  if (event.type === "run.succeeded") return { title: "Answer saved", kind: "end" };
  if (event.type === "run.failed") return { title: "Run failed", kind: "bad" };
  if (event.type === "run.cancelled") return { title: "Run cancelled", kind: "end" };
  return null;
}

function addEvents(view, events) {
  const track = $("track");
  const next = track.querySelector(".next");
  if (next) next.remove();
  for (const event of events.slice(view.shown)) {
    view.shown += 1;
    const stop = describeEvent(event, view.steps);
    if (!stop) continue;
    const at = Date.parse(event.created_at);
    const item = el("li", `stop ${stop.kind || ""}`.trim());
    if (view.lastAt !== null) {
      const gap = Math.max(0, (at - view.lastAt) / 1000);
      item.style.setProperty("--gap", `${Math.min(130, Math.round(6 + 15 * Math.sqrt(gap)))}px`);
      if (gap >= 5) item.append(el("span", "waited", seconds(gap)));
    }
    view.lastAt = at;
    item.append(el("h3", "", stop.title));
    if (stop.text) item.append(el("p", "", String(stop.text)));
    if (stop.input) item.append(el("p", "input", String(stop.input)));
    if (stop.detail) item.append(el("p", "detail", stop.detail));
    track.append(item);
  }
}

function showRun(view, run, events) {
  const created = events.find((e) => e.type === "run.created");
  $("run-task").textContent = created ? created.payload.task : "";
  addEvents(view, events);
  const active = ACTIVE.includes(run.status);
  if (active) {
    const next = el("li", "stop next");
    next.append(el("h3", "", run.status === "pending" ? "Waiting for a worker" : "Working on the next step"));
    $("track").append(next);
  }
  const took = seconds((Date.parse(run.updated_at) - Date.parse(run.created_at)) / 1000);
  const calls = `${run.llm_calls} model ${run.llm_calls === 1 ? "call" : "calls"}`;
  const cost = `$${run.cost_usd.toFixed(4)} at list price`;
  $("status").textContent = {
    pending: "Saved and waiting to start.",
    running: "Running. You can refresh or come back to this address later.",
    succeeded: `Finished in ${took} with ${calls}, ${cost}.`,
    failed: `Failed after ${took} and ${calls}.`,
    cancelled: `Cancelled after ${calls}.`,
  }[run.status];
  const answer = run.status === "succeeded" ? String((run.result || {}).answer ?? "") : "";
  const text = answer || (run.status === "failed" ? run.error || "No reason was recorded." : "");
  $("answer").hidden = !text;
  $("answer").classList.toggle("failed", run.status === "failed");
  $("answer").classList.toggle("long", text.length > 120);
  $("answer-title").textContent = run.status === "failed" ? "Why it failed" : "Answer";
  $("answer-text").textContent = text;
  return active;
}

function clearRun() {
  $("track").replaceChildren();
  $("run-task").textContent = "";
  $("status").textContent = "";
  $("answer").hidden = true;
  $("cancel").hidden = true;
  $("feedback-form").hidden = true;
  $("feedback").value = "";
  $("feedback-note").textContent = "";
}

const newView = (id) => ({ id, timer: 0, shown: 0, lastAt: null, steps: new Set() });

function showExample() {
  stopWatching();
  clearRun();
  $("run-title").textContent = "A finished run";
  showRun(newView(null), EXAMPLE.run, EXAMPLE.events);
}

// ---- watching a run ----

function stopWatching() {
  if (watching) clearTimeout(watching.timer);
  watching = null;
}

function watch(id) {
  stopWatching();
  clearRun();
  $("run-title").textContent = "Your run";
  $("status").textContent = "Loading the run.";
  watching = newView(id);
  poll(watching);
}

async function poll(view) {
  let delay = POLL_MS;
  try {
    // The run first: when it is finished, the events read after it are complete.
    const run = await api(`/runs/${view.id}`);
    const events = await api(`/runs/${view.id}/events`);
    if (view !== watching) return;
    const active = showRun(view, run, events);
    $("cancel").hidden = !active;
    $("feedback-form").hidden = active;
    if (!active) return;
  } catch (err) {
    if (view !== watching) return;
    if (err.status === 401) return signOut("That token is no longer accepted.");
    if (err.status === 404 || err.status === 422) {
      history.replaceState(null, "", location.pathname);
      showExample();
      return problem("That run was not found. It may belong to a different token.");
    }
    delay = RETRY_MS;
    $("status").textContent = "Lost contact with the server. The run is saved; trying again.";
  }
  view.timer = setTimeout(poll, delay, view);
}

function openFromAddress() {
  const id = location.hash.slice(1);
  if (/^[0-9a-f-]{36}$/i.test(id)) watch(id);
  else showExample();
}

// ---- actions ----

$("token-form").addEventListener("submit", (e) => {
  e.preventDefault();
  token = $("token").value.trim();
  if (!/^[\x21-\x7e]+$/.test(token)) return signOut("That token was not accepted. Check it and try again.");
  sessionStorage.setItem(TOKEN_KEY, token);
  $("token").value = "";
  connect();
});

$("forget").addEventListener("click", () => {
  history.replaceState(null, "", location.pathname);
  signOut("");
  showExample();
});

$("task-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const task = $("task").value.trim();
  if (!task) return problem("Type a task first.");
  const arm = new FormData(e.target).get("arm");
  const body = JSON.stringify({ task, arm });
  if (!pendingKey || pendingKey.body !== body) pendingKey = { body, key: crypto.randomUUID() };
  $("start").disabled = true;
  problem("");
  try {
    const run = await api("/runs", { method: "POST", body, headers: { "Idempotency-Key": pendingKey.key } });
    pendingKey = null;
    history.pushState(null, "", `#${run.id}`);
    watch(run.id);
    $("run-title").scrollIntoView({ block: "nearest" });
  } catch (err) {
    if (err.status === 401) signOut("That token is no longer accepted.");
    else problem(err.message);
  } finally {
    $("start").disabled = false;
  }
});

$("cancel").addEventListener("click", async () => {
  const view = watching;
  if (!view) return;
  $("cancel").disabled = true;
  try {
    await api(`/runs/${view.id}/cancel`, { method: "POST" });
  } catch (err) {
    if (err.status !== 409) problem(err.message); // 409: it finished first, the next poll shows it
  } finally {
    $("cancel").disabled = false;
  }
});

$("feedback-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const message = $("feedback").value.trim();
  if (!message || !watching) return;
  try {
    await api("/feedback", { method: "POST", body: JSON.stringify({ message, run_id: watching.id }) });
    $("feedback").value = "";
    $("feedback-note").textContent = "Feedback sent. Thank you.";
  } catch (err) {
    $("feedback-note").textContent = err.message;
  }
});

window.addEventListener("popstate", () => { if (!$("task-form").hidden) openFromAddress(); });

showExample();
connect();
