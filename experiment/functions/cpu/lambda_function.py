# CPU-bound workload: ten 512 x 512 matrix multiplications, single-threaded.
# Returns workload time, CPU time and IDs used by the test harness.
import os
import time

# These must be set BEFORE numpy is imported, or they have no effect.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

rng = np.random.default_rng(42)
X = rng.random((512, 512))
Y = rng.random((512, 512))
REPEATS = 10


def lambda_handler(event, context):
    cpu_start = time.process_time()
    start = time.perf_counter()
    for _ in range(REPEATS):
        result = X @ Y
    end = time.perf_counter()
    cpu_end = time.process_time()
    return {
        "workload_ms": (end - start) * 1000,
        "cpu_ms": (cpu_end - cpu_start) * 1000,
        "checksum": float(result.sum()),
        "request_id": context.aws_request_id,
        "environment_id": context.log_stream_name,
    }
