"""
HTTP-triggerable variant of the ingestion Lambda, fronted by API Gateway
(see infra/terraform/main.tf). Distinct from lambda_handler.py, which is
wired to the S3 upload event (../../../template.yaml, AWS SAM) and expects
that event shape - this one expects an API Gateway HTTP API v2 payload and
lets an authenticated caller trigger ingestion for a specific S3 object
on demand, without waiting for a new upload.
"""

import asyncio
import json
import os
import tempfile

import boto3

from src.pipeline.ingestion import IngestionWorkflow
from src.utils.logger import logger

s3_client = boto3.client("s3")


def handler(event, context):
    """
    API Gateway HTTP API (v2) entrypoint. Expects a JSON body:
    {"bucket": "<s3-bucket>", "key": "<object-key>"}
    """
    try:
        body = json.loads(event.get("body") or "{}")
        bucket_name = body["bucket"]
        object_key = body["key"]
    except (KeyError, json.JSONDecodeError):
        return {"statusCode": 400, "body": json.dumps({"error": "Expected JSON body with bucket and key"})}

    # Own directory per invocation: a warm container can hold files from another one.
    with tempfile.TemporaryDirectory(prefix="ingestion_") as tmp_dir:
        return _ingest(bucket_name, object_key, tmp_dir)


def _ingest(bucket_name: str, object_key: str, tmp_dir: str) -> dict:
    file_path = os.path.join(tmp_dir, object_key.rsplit("/", 1)[-1])

    try:
        logger.info(f"[API_TRIGGER] Downloading {object_key} from {bucket_name}")
        s3_client.download_file(bucket_name, object_key, file_path)
    except Exception as e:  # noqa: BLE001 - Lambda handler boundary: must return a response, never crash
        logger.error(f"[API_TRIGGER] S3 download failed: {e}")
        return {"statusCode": 500, "body": json.dumps({"error": "S3 download failed"})}

    try:
        # source_id: replace only this file's chunks, not the whole index.
        workflow = IngestionWorkflow(source_id=object_key)

        # workflow.run() needs a running loop, see src/jobs/ingestion.py.
        async def _run_workflow() -> None:
            await workflow.run(input_dir=tmp_dir)

        asyncio.run(_run_workflow())
    except Exception as e:  # noqa: BLE001 - Lambda handler boundary: must return a response, never crash
        logger.error(f"[API_TRIGGER] Ingestion workflow failed: {e}")
        return {"statusCode": 500, "body": json.dumps({"error": "Ingestion workflow failed"})}

    return {"statusCode": 200, "body": json.dumps({"message": f"Ingested {object_key}"})}
