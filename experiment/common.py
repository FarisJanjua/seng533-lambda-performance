"""Shared experiment settings. Change values here, not in the other scripts."""
REGION = "us-east-2"
RUNTIME = "python3.12"
ARCH = "x86_64"
TIMEOUT_S = 60
MEMORY_MB = [128, 256, 512, 1024, 1769, 2048, 3008]
WORKLOADS = ["cpu", "io", "baseline"]
PREFIX = "seng533"
ROLE_NAME = "seng533-lambda-role"
EXISTING_FUNCTION = "533_group_2"   # existing function in the account; read only, never changed
# Existing S3 test object. The scripts only read it.
BUCKET = "seng533-payload-521909294502-us-east-2"
OBJECT_KEY = "payload-100MiB.bin"
OBJECT_BYTES = 100 * 1024 * 1024
CPU_REPEATS = 10   # matrix multiplications per call; keep in step with functions/cpu
# AWS's managed Pandas layer, which provides NumPy. Already used by 533_group_2.
NUMPY_LAYER = "arn:aws:lambda:us-east-2:336392948345:layer:AWSSDKPandas-Python312:32"


def function_name(workload):
    return f"{PREFIX}-{workload}"
