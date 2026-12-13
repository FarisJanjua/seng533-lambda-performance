# I/O-bound workload: downloads an S3 object in 1 MiB chunks.
# Returns download time, CPU time, bytes read and IDs used by the test harness.
import os
import time
import uuid

import boto3

# Runs once per cold start
ENV_ID = str(uuid.uuid4())
invocations = 0

BUCKET = os.environ.get("BUCKET", "seng533-payload-521909294502-us-east-2")
KEY = os.environ.get("OBJECT_KEY", "payload-100MiB.bin")
CHUNK = 1024 * 1024  # 1 MiB

# S3 client is created once and reused on warm starts
s3 = boto3.client("s3")


def lambda_handler(event, context):
    global invocations
    invocations += 1

    cpu_start = time.process_time()
    start = time.perf_counter()

    body = s3.get_object(Bucket=BUCKET, Key=KEY)["Body"]
    bytes_read = 0
    while True:
        chunk = body.read(CHUNK)
        if not chunk:
            break
        bytes_read += len(chunk)

    execution_time = time.perf_counter() - start
    cpu_time = time.process_time() - cpu_start

    return {
        "workload": "io",
        "env_id": ENV_ID,
        "environment_id": ENV_ID,
        "request_id": context.aws_request_id,
        "invocation_in_env": invocations,   # 1 = cold start, 2+ = warm
        "memory_mb": context.memory_limit_in_mb,
        "bytes_read": bytes_read,
        "execution_time": execution_time,   # seconds
        "workload_ms": execution_time * 1000,
        "cpu_ms": cpu_time * 1000,
        "throughput_mib_s": (bytes_read / CHUNK) / execution_time,
    }
