"""
S3-triggered ingestion Lambda (../../../template.yaml, AWS SAM).

A text or Markdown file uploaded to the bucket is masked for personal data,
split into chunks and written back as JSON under processed/. There is no
database. It needs only the standard library and boto3, which the Lambda
runtime already provides.
"""

import json
import logging
import os
import re
import tempfile
import urllib.parse

import boto3

from src.core.pii import PIIMasker

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3_client = boto3.client("s3")

OUTPUT_PREFIX = "processed/"
_TEXT_EXTENSIONS = (".md", ".txt")
_MAX_CHUNK_CHARS = 4000
# Notes wrapped in <!-- PRIVATE:START --> ... <!-- PRIVATE:END --> are never stored.
_PRIVATE_BLOCK_RE = re.compile(r"<!--\s*PRIVATE:START\s*-->.*?<!--\s*PRIVATE:END\s*-->", re.IGNORECASE | re.DOTALL)
_PRIVATE_MARKER_RE = re.compile(r"<!--[\s/]*(?:END[\s:_-]*)?PRIVATE\b", re.IGNORECASE)


def split_into_chunks(text: str, max_chars: int = _MAX_CHUNK_CHARS) -> list[str]:
    """Groups paragraphs up to max_chars; a longer paragraph is cut."""
    chunks: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if current and len(current) + len(paragraph) + 2 > max_chars:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}" if current else paragraph
        while len(current) > max_chars:
            chunks.append(current[:max_chars])
            current = current[max_chars:]
    if current:
        chunks.append(current)
    return chunks


def ingest_object(bucket: str, key: str) -> dict:
    """Processes one S3 object and returns a Lambda response."""
    if key.startswith(OUTPUT_PREFIX):
        # Our own output lands in the same bucket: ignoring it prevents a loop.
        return {"statusCode": 200, "body": f"Skipped {key}: already processed."}
    if not key.lower().endswith(_TEXT_EXTENSIONS):
        return {"statusCode": 400, "body": "Only .md and .txt files are supported."}

    # Own directory per invocation: a warm container keeps files between calls.
    with tempfile.TemporaryDirectory(prefix="ingestion_") as tmp_dir:
        path = os.path.join(tmp_dir, "document")
        try:
            s3_client.download_file(bucket, key, path)
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except Exception as e:  # noqa: BLE001 - Lambda boundary: return a response, never crash
            logger.error("Could not read %s: %s", key, e)
            return {"statusCode": 500, "body": "S3 download failed."}

    text = _PRIVATE_BLOCK_RE.sub("", text)
    if _PRIVATE_MARKER_RE.search(text):
        return {"statusCode": 400, "body": "Unbalanced PRIVATE marker: nothing was stored."}

    chunks = split_into_chunks(PIIMasker().mask_text(text))
    output_key = f"{OUTPUT_PREFIX}{key}.json"
    try:
        s3_client.put_object(
            Bucket=bucket,
            Key=output_key,
            Body=json.dumps({"source": key, "chunks": chunks}, ensure_ascii=False).encode(),
            ContentType="application/json",
        )
    except Exception as e:  # noqa: BLE001 - Lambda boundary: return a response, never crash
        logger.error("Could not write %s: %s", output_key, e)
        return {"statusCode": 500, "body": "S3 upload failed."}
    logger.info("Stored %d chunks from %s in %s", len(chunks), key, output_key)
    return {"statusCode": 200, "body": f"Stored {len(chunks)} chunks in {output_key}."}


def handler(event, context):
    """S3 ObjectCreated entrypoint."""
    try:
        record = event["Records"][0]
        bucket = record["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])
    except (KeyError, IndexError):
        logger.error("Event is not a valid S3 put event.")
        return {"statusCode": 400, "body": "Invalid event format."}
    return ingest_object(bucket, key)
