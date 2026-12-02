"""Start a resumable eval run that survives the terminal and the launching session closing.

    uv run python scripts/eval_detached.py local --name v1 --arms cheap mid --retry-errors

On Windows the run is started by Task Scheduler (task "dap-eval-<label>") under pythonw.exe, so
it belongs to no terminal, session, job object or console: runs started from a console were
repeatedly killed at startup by a console Ctrl+C event (exit 0xC000013A). Elsewhere it
is started with nohup semantics (a new session). Output goes to
data/eval_logs/<label>-<time>.log; the command itself is saved next to it as a .cmd file.
"""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "data" / "eval_logs"


def windows(label: str, args: list[str], log: Path) -> None:
    script = log.with_suffix(".cmd")
    # pythonw has no console, so the console Ctrl+C events seen on this machine cannot reach it
    python = Path(sys.executable).with_name("pythonw.exe")
    line = subprocess.list2cmdline(
        [str(python), "-u", "scripts\\run_eval.py", *args, "--progress-every", "10"]
    )
    script.write_text(f'@echo off\r\ncd /d "{ROOT}"\r\n{line} > "{log}" 2>&1\r\n', encoding="utf-8")
    task = f"dap-eval-{label}"
    create = ["schtasks", "/Create", "/F", "/TN", task, "/TR", f'"{script}"', "/SC", "ONCE"]
    subprocess.run([*create, "/ST", "00:00"], check=True, capture_output=True)
    subprocess.run(["schtasks", "/Run", "/TN", task], check=True, capture_output=True)
    print(f"task={task} log={log}")


def posix(args: list[str], log: Path) -> None:
    cmd = [sys.executable, "-u", "scripts/run_eval.py", *args, "--progress-every", "10"]
    with log.open("wb") as out:
        child = subprocess.Popen(
            cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True
        )
    print(f"pid={child.pid} log={log}")


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    label, args = sys.argv[1], sys.argv[2:]
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{label}-{datetime.now():%Y%m%d-%H%M%S}.log"
    if sys.platform == "win32":
        windows(label, args, log)
    else:
        posix(args, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
