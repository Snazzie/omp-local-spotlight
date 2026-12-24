"""Run omp on real bug fixes with local ranking on and off, then compare. Windows only.

Spotlight trims tool output on both sides. "off" gets no ranking, so omp picks the lines by its own rules.

usage: onoff.py prep|run|report REPO WORKDIR [--model M] [--thinking L] [--reps N] [--minutes N] [--limit SECONDS]

REPO is a local clone of the repository named in tasks.json.
"""

import argparse
import collections
import io
import json
import os
import pathlib
import shutil
import statistics
import subprocess
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

URL = "http://127.0.0.1:8791/v1/spotlight"
TASKS = json.loads(pathlib.Path(__file__).with_name("tasks.json").read_text(encoding="utf-8"))["tasks"]
SUFFIX = (
    "\n\nFind the cause in this repository and fix it with a minimal change. Do not ask questions. Do not install packages. "
    "You may run single test files with `bun test ./path`. Stop when the fix is done."
)
PACKAGES = ("", "client", "playwright")
MAX_FILE = 3_000_000
SLOW_RANKING_SECONDS = 1.5
ARMS = {"on": "a", "off": "b"}
NO_RANKING_PORT = 8799
GIT = ["git", "-c", "user.name=bench", "-c", "user.email=bench@localhost", "-c", "commit.gpgsign=false"]


def git(*args):
    return subprocess.run(["git", "-C", str(OPT.repo), *args], capture_output=True, check=True).stdout


def fix_files(task):
    files = git("show", "--name-only", "--format=", TASKS[task]["fix"]).decode().split()
    tests = [f for f in files if ".test." in f]
    return tests, [f for f in files if f not in tests and f.endswith((".ts", ".tsx"))]


def export(rev, target):
    target.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(git("archive", rev))) as archive:
        archive.extractall(target, members=[m for m in archive if m.size < MAX_FILE], filter="data")


def link_packages(target):
    for package in PACKAGES:
        source = OPT.work / "deps" / package / "node_modules"
        if source.is_dir():
            subprocess.run(["cmd", "/c", "mklink", "/J", str(target / package / "node_modules"), str(source)], capture_output=True, check=True)


def put(task, target, files):
    for file in files:
        (target / file).parent.mkdir(parents=True, exist_ok=True)
        (target / file).write_bytes(git("show", f"{TASKS[task]['fix']}:{file}"))


def passes(target, tests):
    for test in tests:
        in_client = test.startswith("client/")
        cwd, path = (target / "client", test[7:]) if in_client else (target, test)
        try:
            if subprocess.run(["bun", "test", f"./{path}"], cwd=cwd, capture_output=True, timeout=60).returncode:
                return False
        except subprocess.TimeoutExpired:
            return False
    return True


def workspace(task, rep, arm):
    return OPT.work / "w" / f"{task}-{rep}{ARMS[arm]}"


def prepare_workspace(job):
    target = workspace(*job)
    if (target / ".git").exists():
        for command in (["reset", "-q", "--hard"], ["clean", "-qfd"]):
            subprocess.run([*GIT, *command], cwd=target, check=True)
        return
    export(TASKS[job[0]]["fix"] + "^", target)
    link_packages(target)
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "snapshot", "--no-verify"]):
        subprocess.run([*GIT, *command], cwd=target, capture_output=True, check=True)


def prep():
    deps = OPT.work / "deps"
    if not deps.exists():
        installed = OPT.work / "install"
        export(TASKS["fuel"]["fix"] + "^", installed)
        # Bun's isolated installs use absolute links, which break when the folders move below.
        # A separate cache, because installed files are hard links into it and an agent may edit them.
        cache = {"BUN_INSTALL_CACHE_DIR": str(OPT.work / "bun-cache")}
        subprocess.run(["bun", "install", "--ignore-scripts", "--frozen-lockfile", "--linker=hoisted"], cwd=installed, env=os.environ | cache, check=True)
        for package in PACKAGES:
            if (installed / package / "node_modules").is_dir():
                (deps / package).mkdir(parents=True, exist_ok=True)
                (installed / package / "node_modules").rename(deps / package / "node_modules")
        shutil.rmtree(installed)
        # Every run shares these packages, so no run may change them.
        user = f"{os.environ['USERDOMAIN']}\\{os.environ['USERNAME']}"
        subprocess.run(["icacls", str(deps), "/deny", f"{user}:(OI)(CI)(WD,AD,DC)", "/q"], capture_output=True, check=True)
    jobs = [(task, rep, arm) for rep in range(1, OPT.reps + 1) for task in TASKS for arm in ARMS]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(prepare_workspace, jobs))
    for task in TASKS:
        target = workspace(task, 1, "off")
        tests, sources = fix_files(task)
        put(task, target, tests)
        before = passes(target, tests)
        put(task, target, sources)
        after = passes(target, tests)
        prepare_workspace((task, 1, "off"))
        print(f"{task}: hidden tests {'pass' if before else 'fail'} before the fix, {'pass' if after else 'fail'} after")
        if before or not after:
            raise SystemExit(f"{task} is not a valid task here")


def check_ranking_is_fast():
    lines = [f"def handler_{i}(value): return value + {i}" for i in range(250)]
    body = json.dumps({"items": lines, "questions": {"q": {"probe": "find handler 90"}}}).encode()
    for _ in range(3):
        began = time.perf_counter()
        urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=60).read()
        seconds = time.perf_counter() - began
        print(f"ranking 250 lines took {seconds:.2f} s")
    if seconds > SLOW_RANKING_SECONDS:
        raise SystemExit("ranking is too slow for a valid run; is something else using the GPU?")


def run_one(task, rep, arm):
    target = workspace(task, rep, arm)
    sessions = OPT.work / "s" / target.name
    sessions.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PI_", "OMP", "STENCIL", "TERN"))}
    command = [
        "omp", "-p", "--model", OPT.model, "--thinking", OPT.thinking, "--config", str(OPT.work / f"{arm}.yml"),
        "--session-dir", str(sessions), "--no-extensions", "--no-rules", "--no-skills", "--no-context-files", "--no-title",
        "--approval-mode", "yolo", "--tools", "read,bash,edit,write,grep,glob", TASKS[task]["prompt"] + SUFFIX,
    ]  # fmt: skip
    began, timed_out = time.time(), False
    process = subprocess.Popen(command, cwd=target, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        process.wait(OPT.limit)
    except subprocess.TimeoutExpired:
        timed_out = True
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
    seconds = round(time.time() - began)
    tests, _ = fix_files(task)
    put(task, target, tests)
    passed = passes(target, tests)
    row = {"task": task, "rep": rep, "arm": arm, "seconds": seconds, "timed_out": timed_out, "exit": process.returncode, "tests_pass": passed, "solved": passed and not timed_out}
    print(row, flush=True)
    return row | measure(sessions)


def new_tokens(row):
    """Tokens the provider had not cached. Cache reads are the same context, sent again with every call."""
    return sum(row.get(f"tokens_{name}", 0) for name in ("input", "output", "cacheWrite"))


def measure(sessions):
    total = collections.Counter()
    causes = collections.Counter()
    for file in sessions.rglob("*.jsonl"):
        for line in file.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry.get("type") == "message":
                message = entry["message"]
                if message["role"] == "assistant":
                    total["model_calls"] += 1
                    total["tool_calls"] += sum(part.get("type") == "toolCall" for part in message["content"])
                    usage = message.get("usage") or {}
                    for name in ("input", "output", "cacheRead", "cacheWrite"):
                        total[f"tokens_{name}"] += usage.get(name, 0)
                        total["tokens"] += usage.get(name, 0)
                elif message["role"] == "toolResult":
                    total["tool_output_chars"] += sum(len(part.get("text", "")) for part in message["content"])
            elif entry.get("customType") == "spotlight:shape":
                ranking = entry["data"].get("spotlight") or {}
                total["rankings"] += ranking.get("calls", 0)
                total["rankings_failed"] += ranking.get("failures", 0)
                causes.update(ranking.get("failureCauses") or {})
    return {**total, "ranking_failure_causes": dict(causes)}


class NoRankingServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        """omp drops its open connections when it exits."""


class NoRanking(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(503)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


def run():
    check_ranking_is_fast()
    threading.Thread(target=NoRankingServer(("127.0.0.1", NO_RANKING_PORT), NoRanking).serve_forever, daemon=True).start()
    urls = {"on": URL, "off": f"http://127.0.0.1:{NO_RANKING_PORT}/v1/spotlight"}
    if (OPT.work / "s").exists():
        shutil.rmtree(OPT.work / "s")
    for arm in ARMS:
        (OPT.work / f"{arm}.yml").write_text(
            f"spotlight:\n  url: {urls[arm]}\n  experiment:\n    enabled: true\n    holdout: 0\n    scoreFree: 0\n"
        )
    began, rows, lock = time.time(), [], threading.Lock()

    def pair(job):
        if time.time() - began > OPT.minutes * 60 - OPT.limit:
            return
        with ThreadPoolExecutor(2) as arms:
            done = list(arms.map(lambda arm: run_one(*job, arm), ARMS))
        with lock:
            rows.extend(done)
            (OPT.work / "results.json").write_text(json.dumps(rows, indent=1))

    with ThreadPoolExecutor(2) as pairs:
        list(pairs.map(pair, [(task, rep) for rep in range(1, OPT.reps + 1) for task in TASKS]))
    report()


def report():
    rows = json.loads((OPT.work / "results.json").read_text())
    print("arm  runs  solved  new tokens  cache reads  model calls  tool output chars  median s  rankings  failed")
    for arm in ARMS:
        mine = [row for row in rows if row["arm"] == arm]
        add = lambda name: sum(row.get(name, 0) for row in mine)
        print(arm, len(mine), add("solved"), sum(map(new_tokens, mine)), add("tokens_cacheRead"), add("model_calls"), add("tool_output_chars"), statistics.median(row["seconds"] for row in mine), add("rankings"), add("rankings_failed"))
        if arm == "on" and add("rankings_failed") > 0.1 * add("rankings"):
            print("INVALID: more than 10% of rankings failed, so 'on' was mostly omp's unranked rules")
        if arm == "off" and add("rankings") != add("rankings_failed"):
            print("INVALID: 'off' runs got rankings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["prep", "run", "report"])
    parser.add_argument("repo", type=pathlib.Path)
    parser.add_argument("work", type=pathlib.Path)
    parser.add_argument("--model", default="opencode-go/deepseek-v4.1-flash")
    parser.add_argument("--thinking", default="low")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--limit", type=int, default=240)
    OPT = parser.parse_args()
    OPT.work = OPT.work.resolve()
    {"prep": prep, "run": run, "report": report}[OPT.step]()
