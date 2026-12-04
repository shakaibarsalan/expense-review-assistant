"""DynamoDB storage, one table.

    item                 pk                    sk          GSI1 (queue)                         GSI2 (by employee)
    claim                CLAIM#<id>            CLAIM       QUEUE#PENDING / <prio>#<time>#<id>   EMP#<employee> / <expense date>#<id>
    receipt marker       RECEIPT#<number>      RECEIPT
    AI settings          CONFIG                AI
    shadow counters      STATS                 <model>|<prompt version>

GSI1 is sparse: only pending claims carry gsi1pk/gsi1sk, and deciding a claim
removes them, so the queue index holds exactly the work left to do, sorted by
priority and then age. GSI2 answers "this employee's claims on this date" for
the duplicate check without a scan.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

from ..review.rules import PriorClaim
from ..schemas import ClaimRecord, FlagCode, HumanDecision
from .base import AiSettings, ConflictError

QUEUE_PK = "QUEUE#PENDING"


def create_table(client: Any, name: str) -> None:
    """Create the table and both GSIs (on-demand billing). Safe to call if it exists."""
    try:
        client.create_table(
            TableName=name,
            BillingMode="PAY_PER_REQUEST",
            AttributeDefinitions=[
                {"AttributeName": a, "AttributeType": "S"} for a in ("pk", "sk", "gsi1pk", "gsi1sk", "gsi2pk", "gsi2sk")
            ],
            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}, {"AttributeName": "sk", "KeyType": "RANGE"}],
            GlobalSecondaryIndexes=[
                {
                    "IndexName": "gsi1",
                    "KeySchema": [{"AttributeName": "gsi1pk", "KeyType": "HASH"}, {"AttributeName": "gsi1sk", "KeyType": "RANGE"}],
                    "Projection": {"ProjectionType": "ALL"},
                },
                {
                    "IndexName": "gsi2",
                    "KeySchema": [{"AttributeName": "gsi2pk", "KeyType": "HASH"}, {"AttributeName": "gsi2sk", "KeyType": "RANGE"}],
                    "Projection": {"ProjectionType": "ALL"},
                },
            ],
        )
        client.get_waiter("table_exists").wait(TableName=name)
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceInUseException":
            raise


def _to_dynamo(data: Any) -> Any:
    # DynamoDB wants Decimal, not float.
    return json.loads(json.dumps(data), parse_float=Decimal)


def _from_dynamo(data: Any) -> Any:
    if isinstance(data, Decimal):
        return int(data) if data == data.to_integral_value() else float(data)
    if isinstance(data, dict):
        return {k: _from_dynamo(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_from_dynamo(v) for v in data]
    return data


def _record(item: dict[str, Any]) -> ClaimRecord:
    return ClaimRecord.model_validate(_from_dynamo(item["record"]))


class DynamoRepository:
    def __init__(self, table_name: str, *, resource: Any = None, region: str | None = None, endpoint_url: str | None = None):
        if resource is None:
            import boto3

            resource = boto3.resource("dynamodb", region_name=region, endpoint_url=endpoint_url)
        self.table = resource.Table(table_name)

    def ping(self) -> None:
        self.table.get_item(Key={"pk": "CONFIG", "sk": "AI"})

    # Claims.

    def put_claim(self, record: ClaimRecord) -> None:
        item: dict[str, Any] = {
            "pk": f"CLAIM#{record.id}",
            "sk": "CLAIM",
            "employee_id": record.employee_id,
            "status": record.status,
            "gsi2pk": f"EMP#{record.employee_id}",
            "gsi2sk": f"{record.claim.expense_date.isoformat()}#{record.id}",
            "record": _to_dynamo(record.model_dump(mode="json")),
        }
        if record.status == "pending":
            item["gsi1pk"] = QUEUE_PK
            item["gsi1sk"] = f"{record.decision.priority}#{record.submitted_at.isoformat()}#{record.id}"
        self.table.put_item(Item=item)

    def get_claim(self, claim_id: str) -> ClaimRecord | None:
        item = self.table.get_item(Key={"pk": f"CLAIM#{claim_id}", "sk": "CLAIM"}).get("Item")
        return _record(item) if item else None

    def receipt_owner(self, receipt_id: str) -> str | None:
        item = self.table.get_item(Key={"pk": f"RECEIPT#{receipt_id.upper()}", "sk": "RECEIPT"}).get("Item")
        return item["claim_id"] if item else None

    def claim_receipt(self, receipt_id: str, claim_id: str) -> bool:
        try:
            self.table.put_item(
                Item={"pk": f"RECEIPT#{receipt_id.upper()}", "sk": "RECEIPT", "claim_id": claim_id},
                ConditionExpression="attribute_not_exists(pk)",
            )
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
                return False
            raise

    def employee_claims_on(self, employee_id: str, day: date) -> list[PriorClaim]:
        resp = self.table.query(
            IndexName="gsi2",
            KeyConditionExpression=Key("gsi2pk").eq(f"EMP#{employee_id}") & Key("gsi2sk").begins_with(f"{day.isoformat()}#"),
        )
        out = []
        for item in resp["Items"]:
            r = _record(item)
            out.append(PriorClaim(r.id, r.claim.merchant, r.claim.expense_date, r.amount_pkr, r.claim.receipt_id))
        return out

    def list_queue(self, limit: int = 50) -> list[ClaimRecord]:
        resp = self.table.query(IndexName="gsi1", KeyConditionExpression=Key("gsi1pk").eq(QUEUE_PK), ScanIndexForward=True, Limit=limit)
        return [_record(i) for i in resp["Items"]]

    def list_for_employee(self, employee_id: str, limit: int = 50) -> list[ClaimRecord]:
        resp = self.table.query(
            IndexName="gsi2", KeyConditionExpression=Key("gsi2pk").eq(f"EMP#{employee_id}"), ScanIndexForward=False, Limit=limit
        )
        records = [_record(i) for i in resp["Items"]]
        return sorted(records, key=lambda r: r.submitted_at, reverse=True)

    def record_decision(
        self,
        claim_id: str,
        *,
        decision: HumanDecision,
        flags: list[FlagCode],
        reviewer_id: str,
        note: str | None,
        decided_at: datetime,
    ) -> ClaimRecord:
        try:
            resp = self.table.update_item(
                Key={"pk": f"CLAIM#{claim_id}", "sk": "CLAIM"},
                ConditionExpression="#status = :pending",
                UpdateExpression=(
                    "SET #status = :decided, #r.#status = :decided, #r.human_decision = :d, #r.human_flags = :f, "
                    "#r.reviewer_id = :rid, #r.reviewer_note = :n, #r.decided_at = :t REMOVE gsi1pk, gsi1sk"
                ),
                ExpressionAttributeNames={"#status": "status", "#r": "record"},
                ExpressionAttributeValues={
                    ":pending": "pending",
                    ":decided": "decided",
                    ":d": decision,
                    ":f": list(flags),
                    ":rid": reviewer_id,
                    ":n": note,
                    ":t": decided_at.isoformat(),
                },
                ReturnValues="ALL_NEW",
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
                raise ConflictError(claim_id) from exc
            raise
        return _record(resp["Attributes"])

    # AI settings and shadow counters.

    def get_ai_settings(self) -> AiSettings | None:
        item = self.table.get_item(Key={"pk": "CONFIG", "sk": "AI"}).get("Item")
        return AiSettings.model_validate(_from_dynamo(item["settings"])) if item else None

    def put_ai_settings(self, settings: AiSettings) -> None:
        self.table.put_item(Item={"pk": "CONFIG", "sk": "AI", "settings": _to_dynamo(settings.model_dump(mode="json"))})

    def add_shadow_counts(self, stats_key: str, counts: dict[str, int]) -> None:
        # ADD is atomic, so concurrent reviewers never lose an increment.
        names = {f"#c{i}": k for i, k in enumerate(counts)}
        values = {f":v{i}": v for i, v in enumerate(counts.values())}
        expr = "ADD " + ", ".join(f"#c{i} :v{i}" for i in range(len(counts)))
        self.table.update_item(
            Key={"pk": "STATS", "sk": stats_key},
            UpdateExpression=expr,
            ExpressionAttributeNames=names,
            ExpressionAttributeValues=values,
        )

    def get_shadow_counts(self, stats_key: str) -> dict[str, int]:
        item = self.table.get_item(Key={"pk": "STATS", "sk": stats_key}).get("Item") or {}
        return {k: int(v) for k, v in item.items() if k not in ("pk", "sk")}

    def list_stats_keys(self) -> list[str]:
        resp = self.table.query(KeyConditionExpression=Key("pk").eq("STATS"), ProjectionExpression="sk")
        return sorted(i["sk"] for i in resp["Items"])
