"""
HTTP variant of the ingestion Lambda, behind API Gateway with IAM
authorization (infra/terraform/main.tf). It processes a chosen S3 object on
demand, without waiting for a new upload.
"""

import json

from src.infra.aws.lambda_handler import ingest_object


def handler(event, context):
    """Expects a JSON body: {"bucket": "<s3-bucket>", "key": "<object-key>"}."""
    try:
        body = json.loads(event.get("body") or "{}")
        bucket = body["bucket"]
        key = body["key"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return {"statusCode": 400, "body": json.dumps({"error": "Expected JSON body with bucket and key"})}

    result = ingest_object(bucket, key)
    return {"statusCode": result["statusCode"], "body": json.dumps({"message": result["body"]})}
