from __future__ import annotations

import pytest
from botocore import UNSIGNED

from openml._api.clients.s3 import ParsedS3URL, S3Client


def test_make_s3_client(mocker) -> None:
    boto_client = mocker.patch("openml._api.clients.s3.boto3.client")
    endpoint = "http://fake.openml.org"
    S3Client._make_s3_client(endpoint)
    kwargs = boto_client.call_args.kwargs
    assert kwargs["endpoint_url"] == endpoint
    assert kwargs["region_name"] == "eu-central-1"
    assert kwargs["config"].signature_version == UNSIGNED
    assert kwargs["config"].s3 == {"addressing_style": "path"}


@pytest.mark.parametrize(
    "proxy",
    [
        "http://proxy.example.com:80",
        "https://proxy.example.com:443",
    ],
)
def test_make_s3_client_with_proxy(mocker, proxy: str) -> None:
    boto_client = mocker.patch("openml._api.clients.s3.boto3.client")
    S3Client._make_s3_client("http://fake.openml.org", proxy=proxy)
    assert boto_client.call_args.kwargs["config"].proxies == {
        "http": proxy,
        "https": proxy,
    }


@pytest.mark.parametrize(
    ("url", "path_prefix", "expected"),
    [
        # explicit s3 path prefix
        (
            "http://fake.openml.org/s3/datasets/0020/dataset_20.pq",
            "s3",
            ParsedS3URL("http://fake.openml.org/s3", "datasets", "0020/dataset_20.pq"),
        ),
        # random path prefix
        (
            "http://fake.openml.org/random/datasets/0020/dataset_20.pq",
            "random",
            ParsedS3URL("http://fake.openml.org/random", "datasets", "0020/dataset_20.pq"),
        ),
        # default path prefix
        (
            "https://fake.openml.org/datasets/0020/dataset_20.pq",
            "default",
            ParsedS3URL("https://fake.openml.org", "datasets", "0020/dataset_20.pq"),
        ),
    ],
)
def test_parse_s3_url(url: str, path_prefix: str, expected: ParsedS3URL) -> None:
    if path_prefix == "default":
        result = S3Client._parse_s3_url(url)
    else:
        result = S3Client._parse_s3_url(url, path_prefix)
    assert result == expected


@pytest.mark.parametrize(
    ("url", "path_prefix"),
    [
        # default prefix, no bucket, no key
        (
            "http://fake.openml.org/",
            "default",
        ),
        # path prefix, bucket, no key
        (
            "http://fake.openml.org/s3/datasets",
            "s3",
        ),
    ],
)
def test_parse_s3_url_rejects_incomplete(url: str, path_prefix: str) -> None:
    kwargs = {"source": url}
    kwargs |= {"path_prefix": path_prefix} if path_prefix == "default" else {}
    with pytest.raises(ValueError, match="object key"):
        S3Client._parse_s3_url(**kwargs)
