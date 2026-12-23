import importlib
import json
import sys
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def aws(mocker):
    """The handler modules with a fake boto3 whose bucket holds one document."""
    boto3 = MagicMock()
    mocker.patch.dict(sys.modules, {"boto3": boto3})
    for name in ("src.infra.aws.lambda_handler", "src.infra.aws.api_trigger_handler"):
        sys.modules.pop(name, None)
    s3 = boto3.client.return_value
    s3.document = "Python developer"

    def download(bucket, key, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(s3.document)

    s3.download_file.side_effect = download
    handler = importlib.import_module("src.infra.aws.lambda_handler")
    api = importlib.import_module("src.infra.aws.api_trigger_handler")
    return handler, api, s3


def s3_event(key):
    return {"Records": [{"s3": {"bucket": {"name": "b"}, "object": {"key": key}}}]}


def stored(s3):
    return json.loads(s3.put_object.call_args.kwargs["Body"])


def test_upload_is_masked_and_written_under_processed(aws):
    handler, _, s3 = aws
    s3.document = "Call (84) 91234-5678\n\n<!-- PRIVATE:START -->\nsecret\n<!-- PRIVATE:END -->\n\nPython"

    assert handler.handler(s3_event("docs/my+cv.md"), None)["statusCode"] == 200

    assert s3.put_object.call_args.kwargs["Key"] == "processed/docs/my cv.md.json"
    assert stored(s3) == {"source": "docs/my cv.md", "chunks": ["Call [PHONE]\n\nPython"]}


def test_own_output_is_ignored_so_the_trigger_cannot_loop(aws):
    handler, _, s3 = aws

    assert handler.handler(s3_event("processed/cv.md.json"), None)["statusCode"] == 200

    s3.download_file.assert_not_called()
    s3.put_object.assert_not_called()


@pytest.mark.parametrize("key, document", [("cv.pdf", "text"), ("cv.md", "x <!-- PRIVATE:START --> secret")])
def test_unsupported_or_unsafe_documents_store_nothing(aws, key, document):
    handler, _, s3 = aws
    s3.document = document

    assert handler.handler(s3_event(key), None)["statusCode"] == 400

    s3.put_object.assert_not_called()


def test_long_documents_are_split(aws):
    handler, _, _ = aws

    chunks = handler.split_into_chunks("a" * 30 + "\n\n" + "b" * 30 + "\n\n" + "c" * 120, max_chars=50)

    assert chunks == ["a" * 30, "b" * 30, "c" * 50, "c" * 50, "c" * 20]


def test_http_trigger_processes_the_chosen_object(aws):
    _, api, s3 = aws

    response = api.handler({"body": json.dumps({"bucket": "b", "key": "cv.md"})}, None)

    assert response["statusCode"] == 200
    assert stored(s3)["chunks"] == ["Python developer"]
    assert api.handler({"body": "{}"}, None)["statusCode"] == 400
