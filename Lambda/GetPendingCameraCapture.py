import json
import boto3

from boto3.dynamodb.conditions import Attr
from botocore.exceptions import ClientError
from decimal import Decimal


# ==========================================
# CONFIGURATION
# ==========================================

TABLE_NAME = "PotholeDetectionEvents"
REGION = "ap-south-1"

dynamodb = boto3.resource(
    "dynamodb",
    region_name=REGION
)

table = dynamodb.Table(TABLE_NAME)


# ==========================================
# JSON SERIALIZATION
# ==========================================

def json_default(value):
    if isinstance(value, Decimal):
        return float(value)

    raise TypeError(
        f"Cannot serialize {type(value).__name__}"
    )


def response(status_code, body):
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*"
        },
        "body": json.dumps(
            body,
            default=json_default
        )
    }


# ==========================================
# LAMBDA HANDLER
# ==========================================

def lambda_handler(event, context):

    try:

        # --------------------------------------
        # Read device ID from query parameters
        # --------------------------------------

        query = event.get(
            "queryStringParameters"
        ) or {}

        device_id = query.get(
            "device_id",
            "CAR001"
        )

        # --------------------------------------
        # Find pending confirmed pothole events
        # --------------------------------------

        scan_kwargs = {
            "FilterExpression": (
                Attr("device_id").eq(device_id)
                & Attr("detection_status").eq(
                    "POTHOLE_CONFIRMED"
                )
                & Attr("capture_status").eq("PENDING")
            )
        }

        pending_events = []

        while True:

            result = table.scan(**scan_kwargs)

            pending_events.extend(
                result.get("Items", [])
            )

            last_key = result.get(
                "LastEvaluatedKey"
            )

            if not last_key:
                break

            scan_kwargs["ExclusiveStartKey"] = (
                last_key
            )

        # --------------------------------------
        # No pending event
        # --------------------------------------

        if not pending_events:

            return response(
                200,
                {
                    "success": True,
                    "pending": False,
                    "message": "No pending camera request"
                }
            )

        # --------------------------------------
        # Select oldest pending event
        # --------------------------------------

        pending_events.sort(
            key=lambda item: item.get(
                "timestamp",
                ""
            )
        )

        selected = pending_events[0]

        event_id = selected["event_id"]

        # --------------------------------------
        # Claim event atomically
        # --------------------------------------
        # Only one camera request can claim this
        # event while its status remains PENDING.

        table.update_item(
            Key={
                "event_id": event_id
            },
            UpdateExpression=(
                "SET capture_status = :claimed"
            ),
            ConditionExpression=(
                "capture_status = :pending "
                "AND detection_status = :confirmed"
            ),
            ExpressionAttributeValues={
                ":claimed": "CAPTURE_REQUESTED",
                ":pending": "PENDING",
                ":confirmed": "POTHOLE_CONFIRMED"
            }
        )

        # --------------------------------------
        # Return event ID and GPS coordinates
        # --------------------------------------

        body = {
            "success": True,
            "pending": True,
            "event_id": event_id,
            "device_id": selected.get(
                "device_id",
                device_id
            ),
            "capture_status": "CAPTURE_REQUESTED"
        }

        if "latitude" in selected:
            body["latitude"] = selected["latitude"]

        if "longitude" in selected:
            body["longitude"] = selected["longitude"]

        if "distance_cm" in selected:
            body["distance_cm"] = selected["distance_cm"]

        if "timestamp" in selected:
            body["timestamp"] = selected["timestamp"]

        return response(200, body)

    except ClientError as error:

        code = error.response.get(
            "Error",
            {}
        ).get(
            "Code",
            "Unknown"
        )

        # Another camera request may have claimed
        # the event after the scan.
        if code == "ConditionalCheckFailedException":

            return response(
                200,
                {
                    "success": True,
                    "pending": False,
                    "message": "Event already claimed; poll again"
                }
            )

        print("AWS ERROR:", str(error))

        return response(
            500,
            {
                "success": False,
                "error": "Unable to retrieve camera request"
            }
        )

    except Exception as error:

        print("ERROR:", str(error))

        return response(
            500,
            {
                "success": False,
                "error": "Unable to retrieve camera request"
            }
        )