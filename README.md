# Cold Starts, Memory and Cost in AWS Lambda

SENG 533 (University of Calgary, Fall 2026), Group 2: Aiden Lambert, Ayodeji Fatokun,
Jacelynn Doan, Faris Janjua.

This repository holds the code, raw measurements and analysis for our study of how
memory allocation and cold starts affect the latency, CPU utilization and cost of
AWS Lambda functions with different resource profiles.

## Repository layout

| Folder | Contents |
|---|---|
| `experiment/functions/` | The three Lambda workloads under test |
| `experiment/` | `deploy.py` creates the functions; `run_experiment.py` runs the measurements; `common.py` holds all settings |
| `data/` | Raw per-invocation measurements, one CSV per workload and session |
| `analysis/` | `analyze_all.py` builds every table and figure from `data/` |
| `results/` | The figures and tables used in the report |

## System under test

- AWS Lambda, region us-east-2 (Ohio), Python 3.12, x86_64, no VPC, 60 s timeout.
- Memory levels: 128, 256, 512, 1024, 1769, 2048 and 3008 MB (3008 MB is the
  account's maximum; 1769 MB is the size at which Lambda allocates one full vCPU).

## Workloads

| Workload | Function | What it does |
|---|---|---|
| CPU-bound | `seng533-cpu` | Ten 512 x 512 NumPy matrix multiplications, single-threaded (thread limits are set before NumPy is imported). NumPy comes from the AWS SDK for pandas Lambda layer. |
| I/O-bound | `seng533-io` | Downloads a 100 MiB object from an S3 bucket in the same region in 1 MiB chunks. The S3 client is created once per environment and reused. |
| Baseline | `seng533-baseline` | Returns a short response, with no computation or layers. |

## Measurement method

`run_experiment.py` runs in AWS CloudShell (us-east-2; Intel Xeon Platinum 8275CL,
2 vCPUs, 3.7 GiB RAM), which is separate from the Lambda environments under test.
Invocations are synchronous and sequential. For each memory level the script sets the
function's memory, then:

- **Cold start:** updates an environment variable so Lambda must create a new execution
  environment, then invokes once. The sample is kept only if Lambda reports an
  Init Duration.
- **Warm start:** invokes repeatedly against one environment. A sample is kept only if
  it has no Init Duration and reports the same environment ID.

Invalid samples are excluded and retried. The order of memory levels and start types is
randomized in each session. Each workload was measured in two sessions, each with
30 cold and 100 warm samples per memory level (5,460 valid samples in total).

Sessions: baseline on 2026-11-05 and 2026-12-13; CPU both on 2026-12-13 (UTC, back to
back); I/O on 2026-12-13 overnight and midday. Baseline session 1 was collected with an
earlier version of the same harness that used the same method, before the CPU and I/O
functions were added. Some sessions ran at the same time on separate functions.

### Recorded fields (`data/*.csv`)

| Field | Meaning |
|---|---|
| `session`, `workload`, `memory_mb`, `start_type` | Experimental factors |
| `valid` | 1 if the sample met the cold or warm check above |
| `client_ms` | Latency seen by the client, timed around the invoke call |
| `init_ms`, `duration_ms`, `billed_ms`, `max_memory_mb` | From Lambda's REPORT log line |
| `workload_ms` | Time spent on the workload, measured inside the function |
| `cpu_ms` | CPU time used during the workload (`time.process_time()`); CPU utilization = `cpu_ms / workload_ms` |
| `bytes_read` | Bytes downloaded (I/O workload) |
| `request_id`, `environment_id`, `timestamp_utc` | Traceability |

Cost per 1,000 invocations uses AWS's published US East (Ohio) x86 rates:
$0.0000166667 per GB-second and $0.20 per million requests. Billed Duration includes
the init phase on cold starts.

## Reproducing the results

Analysis only (needs Python 3 with pandas, scipy and matplotlib):

    pip install pandas scipy matplotlib
    python3 analysis/analyze_all.py data results

Re-running the experiment (in AWS CloudShell, us-east-2; creates three Lambda functions
and reads an existing S3 object named in `experiment/common.py`):

    cd experiment
    pip3 install boto3
    python3 deploy.py --workloads cpu io baseline
    python3 run_experiment.py --smoke --workloads cpu io baseline
    python3 run_experiment.py --session 1 --workloads cpu --out cpu_session1.csv

If a run stops, re-run the same command: completed samples are kept and it continues.

## Statistical analysis

`analyze_all.py` reports 95% t-intervals for means, bootstrap 95% intervals for medians
and 95th percentiles, and Welch's t-test with a 95% interval for the difference in means
between sessions (`results/session_comparison.csv`).
