"""What one invocation works with: its settings, its AWS clients and the dispatch folder."""

import datetime as dt
import json
import os
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields
from functools import cached_property
from typing import cast

import boto3  # pyright: ignore[reportMissingTypeStubs] - boto3 ships no types
from botocore.exceptions import (  # pyright: ignore[reportMissingTypeStubs] - as above
    ClientError,
)

from crucible.dispatcher.aws import (
    CloudWatchClient,
    Ec2Client,
    LambdaClient,
    ListedObject,
    S3Client,
    SnsClient,
)

PRODUCTION = "prod"

#: New York's offset from UTC in winter. In summer a date taken with it is a day behind for one hour
#: a night, when no session runs.
NEW_YORK_OFFSET = dt.timedelta(hours=-5)


@dataclass(frozen=True)
class Settings:
    """The function's environment: each field is the variable of the same name in capitals.

    A variable without a default must be set, and a missing one fails the invocation.
    """

    aws_lambda_function_name: str
    launch_template_id: str
    instance_types: str
    trader_instance_profile_arn: str
    metric_namespace: str
    ne_env: str
    store_bucket: str
    data_bucket: str
    universe_uri: str
    release_pointer_uri: str
    model_registry_uri: str
    cloudtrail_archive_uri: str
    cost_sink_bucket: str
    cost_sink_prefix: str
    pages_topic_arn: str
    muted_topic_arn: str
    job_region: str
    liquidity_floor_usd: str
    llm_cap_usd: str
    gitleaks_version: str
    gitleaks_sha256: str
    router_edge_url: str
    router_consumer_secret_name: str
    #: Only outside production: production's history is read for the days before this date.
    read_through_before: str = ""
    #: Only where the full-universe replay is offered.
    replay_universe_uri: str = ""
    #: Only where failures wake the fixer; empty switches that off.
    sf_watch_router_function: str = ""

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "Settings":
        settings = cls(
            **{
                field.name: environment[field.name.upper()]
                for field in fields(cls)
                if field.default is MISSING or field.name.upper() in environment
            }
        )
        if not (settings.is_production or settings.read_through_before):
            raise RuntimeError("READ_THROUGH_BEFORE must be set outside production")
        return settings

    @property
    def candidate_types(self) -> list[str]:
        """The instance types a job may run on. The first is the one bought on demand."""
        return self.instance_types.split(",")

    @property
    def is_production(self) -> bool:
        return self.ne_env == PRODUCTION


def _client(service: str) -> object:
    return cast("object", boto3.client(service))  # pyright: ignore[reportUnknownMemberType] - as above


class Context:
    """The settings, the invocation's id, and each AWS client made on first use.

    Lambda gives the retries of a failed invocation the same `request_id`.
    """

    def __init__(self, settings: Settings, request_id: str) -> None:
        self.settings = settings
        self.request_id = request_id

    @cached_property
    def ec2(self) -> Ec2Client:
        return cast("Ec2Client", _client("ec2"))

    @cached_property
    def s3(self) -> S3Client:
        return cast("S3Client", _client("s3"))

    @cached_property
    def cloudwatch(self) -> CloudWatchClient:
        return cast("CloudWatchClient", _client("cloudwatch"))

    @cached_property
    def functions(self) -> LambdaClient:
        return cast("LambdaClient", _client("lambda"))

    @cached_property
    def topics(self) -> SnsClient:
        return cast("SnsClient", _client("sns"))

    def now(self) -> dt.datetime:
        return dt.datetime.now(dt.UTC)

    def now_text(self) -> str:
        """The time as every record of the store writes it."""
        return self.now().strftime("%Y-%m-%dT%H:%M:%SZ")

    def read_document(self, name: str) -> dict[str, object]:
        """A JSON object of the store bucket. Raises when it is absent or not readable."""
        body = self.s3.get_object(Bucket=self.settings.store_bucket, Key=name)["Body"].read()
        return cast("dict[str, object]", json.loads(body))

    def write_document(
        self, name: str, document: Mapping[str, object], *, sort_keys: bool = False
    ) -> None:
        self.write_text(name, json.dumps(document, sort_keys=sort_keys), "application/json")

    def created_document(self, name: str, document: Mapping[str, object]) -> bool:
        """Write a document that must not exist yet. False when another invocation wrote it first.

        Of two writers at once S3 lets exactly one win.
        """
        try:
            self.s3.put_object(
                Bucket=self.settings.store_bucket,
                Key=name,
                Body=json.dumps(document).encode("utf-8"),
                ContentType="application/json",
                IfNoneMatch="*",
            )
        except ClientError as error:
            answer = cast("dict[str, dict[str, str]]", error.response)
            if answer["Error"]["Code"] != "PreconditionFailed":
                raise
            return False
        return True

    def write_text(self, name: str, text: str, content_type: str) -> None:
        self.s3.put_object(
            Bucket=self.settings.store_bucket,
            Key=name,
            Body=text.encode("utf-8"),
            ContentType=content_type,
        )

    def listed(self, start: str) -> list[ListedObject]:
        """The objects whose name begins with `start`, up to the 1000 S3 returns at once.

        Absence is decided from a listing: reading an absent object is refused, not reported absent.
        """
        found = self.s3.list_objects_v2(Bucket=self.settings.store_bucket, Prefix=start)
        return found.get("Contents", [])


def current_context(request_id: str) -> Context:
    return Context(Settings.from_environment(os.environ), request_id)
