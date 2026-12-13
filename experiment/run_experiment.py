#!/usr/bin/env python3
"""Runs the cold and warm experiment and appends every sample to a CSV.
Only run one copy per workload at a time, because it changes the function's memory.

If it stops for any reason, run the same command again: finished samples are
kept and it carries on from where it stopped."""
import argparse, base64, csv, json, random, re, time, uuid
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

import common as c

FIELDS = ["session", "timestamp_utc", "workload", "memory_mb", "start_type", "valid",
          "request_id", "environment_id", "client_ms", "init_ms", "duration_ms",
          "billed_ms", "max_memory_mb", "workload_ms", "cpu_ms", "bytes_read", "error"]
REPORT = {
    "init_ms": r"Init Duration:\s*([\d.]+) ms",
    "duration_ms": r"(?<!Init )(?<!Billed )Duration:\s*([\d.]+) ms",
    "billed_ms": r"Billed Duration:\s*([\d.]+) ms",
    "max_memory_mb": r"Max Memory Used:\s*([\d.]+) MB",
    "configured_mb": r"Memory Size:\s*(\d+) MB",
}


def parse_report(log_tail):
    text = base64.b64decode(log_tail).decode("utf-8", "replace")
    lines = [l for l in text.splitlines() if l.startswith("REPORT")]
    if not lines:
        return {}
    found = {}
    for field, pattern in REPORT.items():
        match = re.search(pattern, lines[-1])
        if match:
            found[field] = float(match.group(1))
    return found


def invoke(lam, name):
    """One synchronous call. Client latency is timed around this call only."""
    start = time.perf_counter()
    response = lam.invoke(FunctionName=name, LogType="Tail", Payload=b"{}")
    body = response["Payload"].read()
    client_ms = (time.perf_counter() - start) * 1000
    row = {"client_ms": round(client_ms, 3)}
    row.update(parse_report(response.get("LogResult", "")))
    if response.get("FunctionError"):
        row["error"] = body.decode("utf-8", "replace")[:300]
        return row
    payload = json.loads(body)
    for key in ("request_id", "environment_id", "workload_ms", "cpu_ms", "bytes_read"):
        if key in payload:
            row[key] = payload[key]
    return row


def wait_updated(lam, name):
    lam.get_waiter("function_updated_v2").wait(
        FunctionName=name, WaiterConfig={"Delay": 1, "MaxAttempts": 120})


def set_memory(lam, name, memory):
    lam.update_function_configuration(FunctionName=name, MemorySize=memory)
    wait_updated(lam, name)


def force_cold(lam, name, variables):
    """Changing an environment variable makes Lambda start a fresh environment."""
    variables = dict(variables, COLD_TOKEN=uuid.uuid4().hex)
    lam.update_function_configuration(FunctionName=name, Environment={"Variables": variables})
    wait_updated(lam, name)


class Results:
    def __init__(self, path):
        self.path = Path(path)
        self.done = {}
        if self.path.exists():
            with self.path.open(newline="") as f:
                for r in csv.DictReader(f):
                    if r["valid"] == "1":
                        key = (r["session"], r["workload"], r["memory_mb"], r["start_type"])
                        self.done[key] = self.done.get(key, 0) + 1
        new_file = not self.path.exists()
        self.file = self.path.open("a", newline="")
        self.writer = csv.DictWriter(self.file, FIELDS, extrasaction="ignore")
        if new_file:
            self.writer.writeheader()

    def count(self, session, workload, memory, start_type):
        return self.done.get((str(session), workload, str(memory), start_type), 0)

    def add(self, row):
        self.writer.writerow(row)
        self.file.flush()
        if row["valid"]:
            key = (str(row["session"]), row["workload"], str(row["memory_mb"]), row["start_type"])
            self.done[key] = self.done.get(key, 0) + 1


def base_row(session, workload, memory, start_type):
    return {"session": session, "workload": workload, "memory_mb": memory,
            "start_type": start_type,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def run_cold(lam, results, session, workload, memory, target):
    name = c.function_name(workload)
    variables = lam.get_function_configuration(FunctionName=name)["Environment"]["Variables"]
    set_memory(lam, name, memory)
    attempts = 0
    while results.count(session, workload, memory, "cold") < target:
        attempts += 1
        if attempts > target * 2 + 5:
            print(f"  giving up on {name} {memory} MB cold: too many invalid samples")
            return
        force_cold(lam, name, variables)
        row = base_row(session, workload, memory, "cold")
        row.update(invoke(lam, name))
        row["valid"] = int("error" not in row and "init_ms" in row
                           and row.get("configured_mb") == memory)
        results.add(row)


def run_warm(lam, results, session, workload, memory, target):
    name = c.function_name(workload)
    set_memory(lam, name, memory)
    first = invoke(lam, name)        # this call only makes sure an environment exists
    environment = first.get("environment_id")
    attempts = 0
    while results.count(session, workload, memory, "warm") < target:
        attempts += 1
        if attempts > target * 2 + 5:
            print(f"  giving up on {name} {memory} MB warm: too many invalid samples")
            return
        row = base_row(session, workload, memory, "warm")
        row.update(invoke(lam, name))
        row["valid"] = int("error" not in row and "init_ms" not in row
                           and row.get("configured_mb") == memory
                           and row.get("environment_id") == environment)
        results.add(row)
        # If Lambda replaced the environment, this sample is excluded and the
        # next calls are measured against the new, now-warm environment.
        if not row["valid"] and "error" not in row:
            environment = row.get("environment_id") or environment


def smoke_test(lam, workloads):
    """One cold and one warm call per memory size, with no data saved."""
    failures = 0
    for workload in workloads:
        name = c.function_name(workload)
        variables = lam.get_function_configuration(FunctionName=name)["Environment"]["Variables"]
        for memory in c.MEMORY_MB:
            set_memory(lam, name, memory)
            force_cold(lam, name, variables)
            cold, warm = invoke(lam, name), invoke(lam, name)
            ok = ("error" not in cold and "error" not in warm
                  and "init_ms" in cold and "init_ms" not in warm
                  and cold.get("configured_mb") == memory)
            failures += not ok
            print(f"{'OK  ' if ok else 'FAIL'} {name} {memory} MB: cold init={cold.get('init_ms')} ms, "
                  f"cold run={cold.get('duration_ms')} ms, warm run={warm.get('duration_ms')} ms, "
                  f"warm cpu={warm.get('cpu_ms')} ms, max memory={cold.get('max_memory_mb')} MB "
                  f"{(cold.get('error') or warm.get('error') or '')[:200]}", flush=True)
    print(f"\n{failures} of {len(workloads) * len(c.MEMORY_MB)} configurations failed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=int, help="1, 2 or 3")
    parser.add_argument("--cold", type=int, default=30, help="cold samples per memory size")
    parser.add_argument("--warm", type=int, default=100, help="warm samples per memory size")
    parser.add_argument("--smoke", action="store_true", help="quick check that every size works")
    parser.add_argument("--workloads", nargs="+", choices=c.WORKLOADS, required=True,
                        help="which workloads to run, for example: --workloads cpu")
    parser.add_argument("--out", default="results.csv")
    args = parser.parse_args()
    if not args.smoke and args.session is None:
        parser.error("use --smoke or --session N")

    # Invokes never retry, so a retry can't inflate a latency sample.
    lam = boto3.client("lambda", region_name=c.REGION, config=Config(
        read_timeout=c.TIMEOUT_S + 15, retries={"total_max_attempts": 1}))
    control = boto3.client("lambda", region_name=c.REGION, config=Config(
        retries={"mode": "adaptive", "total_max_attempts": 8}))

    class Client:   # invokes without retries, configuration calls with them
        invoke = staticmethod(lam.invoke)
        update_function_configuration = staticmethod(control.update_function_configuration)
        get_function_configuration = staticmethod(control.get_function_configuration)
        get_waiter = staticmethod(control.get_waiter)

    if args.smoke:
        return smoke_test(Client, args.workloads)

    tasks = [(w, m, s) for w in args.workloads for m in c.MEMORY_MB for s in ("cold", "warm")]
    random.Random(1000 + args.session).shuffle(tasks)   # order differs per session
    results = Results(args.out)
    started = time.time()
    for number, (workload, memory, start_type) in enumerate(tasks, 1):
        target = args.cold if start_type == "cold" else args.warm
        have = results.count(args.session, workload, memory, start_type)
        print(f"[{number}/{len(tasks)}] {workload} {memory} MB {start_type}: "
              f"{have}/{target} ({(time.time() - started) / 60:.1f} min)", flush=True)
        if have >= target:
            continue
        runner = run_cold if start_type == "cold" else run_warm
        try:
            runner(Client, results, args.session, workload, memory, target)
        except ClientError as e:
            print(f"  error, moving on (run again to retry): {e}")
    print(f"\nFinished in {(time.time() - started) / 60:.1f} min. Results: {args.out}")


if __name__ == "__main__":
    main()
