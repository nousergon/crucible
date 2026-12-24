"""The AWS calls this function makes and the parts of their answers it reads.

boto3 ships no types. Requests stay open keyword arguments, because AWS checks them.
"""

import datetime as dt
from typing import NotRequired, Protocol, TypedDict


class Tag(TypedDict):
    Key: str
    Value: str


class Placement(TypedDict):
    AvailabilityZone: NotRequired[str]


class StateReason(TypedDict):
    Code: NotRequired[str]


class Instance(TypedDict):
    InstanceId: str
    LaunchTime: dt.datetime
    InstanceType: NotRequired[str]
    SubnetId: NotRequired[str]
    Placement: NotRequired[Placement]
    StateReason: NotRequired[StateReason]
    #: Absent on an on-demand machine.
    InstanceLifecycle: NotRequired[str]
    Tags: NotRequired[list[Tag]]


class InstanceList(TypedDict):
    Instances: list[Instance]


class DescribedInstances(TypedDict):
    Reservations: list[InstanceList]


class Pool(TypedDict):
    InstanceType: NotRequired[str]
    SubnetId: NotRequired[str]
    AvailabilityZone: NotRequired[str]


class PoolChoice(TypedDict):
    Overrides: NotRequired[Pool]


class FleetInstances(TypedDict):
    InstanceIds: NotRequired[list[str]]
    InstanceType: NotRequired[str]
    SubnetId: NotRequired[str]
    LaunchTemplateAndOverrides: NotRequired[PoolChoice]


class FleetError(TypedDict):
    ErrorCode: NotRequired[str]


class Fleet(TypedDict):
    Instances: NotRequired[list[FleetInstances]]
    Errors: NotRequired[list[FleetError]]


class Subnet(TypedDict):
    SubnetId: str


class DescribedSubnets(TypedDict):
    Subnets: list[Subnet]


class TemplateVersion(TypedDict):
    VersionNumber: int
    VersionDescription: NotRequired[str]


class DescribedTemplateVersions(TypedDict):
    LaunchTemplateVersions: list[TemplateVersion]
    NextToken: NotRequired[str]


class CreatedTemplateVersion(TypedDict):
    LaunchTemplateVersion: TemplateVersion


class DeletedTemplateVersions(TypedDict):
    UnsuccessfullyDeletedLaunchTemplateVersions: NotRequired[list[object]]


class Ec2Client(Protocol):
    def describe_instances(self, **request: object) -> DescribedInstances: ...
    def describe_subnets(self, **request: object) -> DescribedSubnets: ...
    def describe_launch_template_versions(self, **request: object) -> DescribedTemplateVersions: ...
    def create_launch_template_version(self, **request: object) -> CreatedTemplateVersion: ...
    def delete_launch_template_versions(self, **request: object) -> DeletedTemplateVersions: ...
    def create_fleet(self, **request: object) -> Fleet: ...
    def run_instances(self, **request: object) -> InstanceList: ...


class ObjectBody(Protocol):
    def read(self) -> bytes: ...


class StoredObject(TypedDict):
    Body: ObjectBody


class ListedObject(TypedDict):
    Key: str
    LastModified: dt.datetime


class ObjectListing(TypedDict):
    Contents: NotRequired[list[ListedObject]]


class S3Client(Protocol):
    def get_object(self, **request: object) -> StoredObject: ...
    def put_object(self, **request: object) -> object: ...
    def list_objects_v2(self, **request: object) -> ObjectListing: ...


class CloudWatchClient(Protocol):
    def put_metric_data(self, **request: object) -> object: ...


class SnsClient(Protocol):
    def publish(self, **request: object) -> object: ...


class LambdaContext(Protocol):
    aws_request_id: str


class LambdaClient(Protocol):
    def invoke(self, **request: object) -> object: ...
