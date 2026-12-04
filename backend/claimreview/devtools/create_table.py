"""Create the DynamoDB table and its GSIs. Used by docker-compose against DynamoDB Local.

    DYNAMODB_ENDPOINT=http://localhost:8000 python -m claimreview.devtools.create_table
"""

import os

import boto3

from claimreview.store.dynamo import create_table

if __name__ == "__main__":
    client = boto3.client(
        "dynamodb",
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
        endpoint_url=os.environ.get("DYNAMODB_ENDPOINT") or None,
    )
    name = os.environ.get("DYNAMODB_TABLE", "expense-review")
    create_table(client, name)
    print(f"table {name} ready")
