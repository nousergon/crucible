"""The Lambda function that starts one machine to run one crucible job.

The deployed zip holds this package and nothing else, so its modules import only each other, the
standard library and boto3. Which trading day a job runs for, whether it is due and what a failure
means are decided by the job on the machine, not here.
"""
