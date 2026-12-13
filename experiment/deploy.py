#!/usr/bin/env python3
"""Creates or updates the test functions seng533-cpu, seng533-io and seng533-baseline.
Safe to run again. Reads the existing S3 test object but never changes it, and never
changes 533_group_2. run_experiment.py sets each function's memory as it goes."""
import argparse, io, json, sys, time, zipfile
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

import common as c

HERE = Path(__file__).parent


def denied(err):
    return err.response["Error"]["Code"] in (
        "AccessDenied", "AccessDeniedException", "UnauthorizedOperation")


def check_object(s3):
    head = s3.head_object(Bucket=c.BUCKET, Key=c.OBJECT_KEY)
    print(f"Found s3://{c.BUCKET}/{c.OBJECT_KEY} ({head['ContentLength']} bytes)")
    if head["ContentLength"] != c.OBJECT_BYTES:
        print(f"WARNING: expected {c.OBJECT_BYTES} bytes. Check the S3 object before running tests.")


def ensure_role(iam, lam):
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"},
        "Action": "sts:AssumeRole"}]}
    policy = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Action": "s3:GetObject",
        "Resource": f"arn:aws:s3:::{c.BUCKET}/*"}]}
    try:
        try:
            arn = iam.get_role(RoleName=c.ROLE_NAME)["Role"]["Arn"]
            print(f"Role exists: {arn}")
        except ClientError as e:
            if e.response["Error"]["Code"] != "NoSuchEntity":
                raise
            arn = iam.create_role(RoleName=c.ROLE_NAME,
                                  AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
            print(f"Created role: {arn}")
            time.sleep(10)  # new roles take a few seconds to become usable
        iam.attach_role_policy(RoleName=c.ROLE_NAME, PolicyArn=(
            "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"))
        iam.put_role_policy(RoleName=c.ROLE_NAME, PolicyName="read-test-object",
                            PolicyDocument=json.dumps(policy))
        return arn
    except ClientError as e:
        if not denied(e):
            raise
        arn = lam.get_function_configuration(FunctionName=c.EXISTING_FUNCTION)["Role"]
        print("WARNING: not allowed to change roles, so reusing the role of "
              f"{c.EXISTING_FUNCTION}:\n  {arn}\n"
              "  The I/O function will fail unless that role can read the S3 object.")
        return arn


def package(workload):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(HERE / "functions" / workload / "lambda_function.py", "lambda_function.py")
    return buffer.getvalue()


def ensure_function(lam, workload, role):
    name = c.function_name(workload)
    code = package(workload)
    env = {"COLD_TOKEN": "initial"}
    if workload == "io":
        env.update(BUCKET=c.BUCKET, OBJECT_KEY=c.OBJECT_KEY)
    config = dict(Runtime=c.RUNTIME, Role=role, MemorySize=c.MEMORY_MB[0],
                  Timeout=c.TIMEOUT_S, Handler="lambda_function.lambda_handler",
                  Environment={"Variables": env},
                  Layers=[c.NUMPY_LAYER] if workload == "cpu" else [])
    try:
        lam.create_function(FunctionName=name, Code={"ZipFile": code},
                            Architectures=[c.ARCH], Publish=False, **config)
        print(f"Created {name}")
    except ClientError as e:
        if e.response["Error"]["Code"] != "ResourceConflictException":
            raise
        lam.update_function_code(FunctionName=name, ZipFile=code)
        lam.get_waiter("function_updated_v2").wait(FunctionName=name)
        lam.update_function_configuration(FunctionName=name, **config)
        print(f"Updated {name}")
    lam.get_waiter("function_active_v2").wait(FunctionName=name)
    lam.get_waiter("function_updated_v2").wait(FunctionName=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", nargs="+", choices=c.WORKLOADS, required=True,
                        help="which functions to deploy, for example: --workloads cpu io")
    args = parser.parse_args()
    session = boto3.Session(region_name=c.REGION)
    account = session.client("sts").get_caller_identity()["Account"]
    print(f"Account {account}, region {c.REGION}")
    lam, s3, iam = (session.client(x) for x in ("lambda", "s3", "iam"))
    try:
        if "io" in args.workloads:
            check_object(s3)
        role = ensure_role(iam, lam)
        for workload in args.workloads:
            ensure_function(lam, workload, role)
    except ClientError as e:
        sys.exit(f"\nSTOPPED: {e}\nFix the error above and run deploy.py again.")
    print("\nDeploy finished. Next: run the smoke test from the README.")


if __name__ == "__main__":
    main()
