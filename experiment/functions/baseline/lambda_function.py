# Baseline workload: no computation; returns only the IDs used by the test harness.
def lambda_handler(event, context):
    return {
        "request_id": context.aws_request_id,
        "environment_id": context.log_stream_name,
    }
