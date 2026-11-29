import json
import boto3
import uuid

from decimal import Decimal
from datetime import datetime, timezone


# ==========================================
# DynamoDB
# ==========================================

dynamodb = boto3.resource("dynamodb")

table = dynamodb.Table("PotholeDetectionEvents")


# ==========================================
# Ground-level calibration
# ==========================================

GROUND_MIN = Decimal("7.0")
GROUND_MAX = Decimal("8.5")

CONFIRM_COUNT = 2

STATE_ID = "STATE#CAR001"


# ==========================================
# Lambda
# ==========================================

def lambda_handler(event, context):

    try:

        # ======================================
        # Read request body
        # ======================================

        body = event.get("body")

        if isinstance(body, str):
            data = json.loads(body or "{}")
        elif isinstance(body, dict):
            data = body
        else:
            data = {}

        # ======================================
        # Sensor data
        # ======================================

        device_id = data.get("device_id", "UNKNOWN")

        distance_value = data.get("distance_cm")

        if distance_value is None:
            raise ValueError("distance_cm is required")

        distance = Decimal(str(distance_value))

        # ======================================
        # GPS
        # ======================================

        latitude_value = data.get("latitude")
        longitude_value = data.get("longitude")

        latitude = None
        longitude = None

        if latitude_value is not None:
            latitude = Decimal(str(latitude_value))

            if not Decimal("-90") <= latitude <= Decimal("90"):
                raise ValueError("Invalid latitude")

        if longitude_value is not None:
            longitude = Decimal(str(longitude_value))

            if not Decimal("-180") <= longitude <= Decimal("180"):
                raise ValueError("Invalid longitude")

        # ======================================
        # Read previous detection state
        # ======================================

        state_response = table.get_item(
            Key={"event_id": STATE_ID}
        )

        state = state_response.get("Item", {})

        candidate_count = int(
            state.get("candidate_count", 0)
        )

        # ======================================
        # Detect pothole candidate
        # ======================================

        pothole_detected = False
        detection_status = "NORMAL"

        if distance < GROUND_MIN:

            detection_status = "ROAD_RISE"
            candidate_count = 0

        elif GROUND_MIN <= distance <= GROUND_MAX:

            detection_status = "NORMAL"
            candidate_count = 0

        else:

            detection_status = "POTHOLE_CANDIDATE"
            candidate_count += 1

            if candidate_count >= CONFIRM_COUNT:

                pothole_detected = True
                detection_status = "POTHOLE_CONFIRMED"

                candidate_count = 0

        # ======================================
        # Save current detection state
        # ======================================

        table.put_item(
            Item={
                "event_id": STATE_ID,
                "device_id": device_id,
                "last_distance": distance,
                "candidate_count": candidate_count
            }
        )

        # ======================================
        # Create sensor event
        # ======================================

        event_id = str(uuid.uuid4())

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        item = {
            "event_id": event_id,
            "device_id": device_id,
            "timestamp": timestamp,
            "distance_cm": distance,
            "detection_status": detection_status,
            "pothole_detected": pothole_detected
        }

        if latitude is not None:
            item["latitude"] = latitude

        if longitude is not None:
            item["longitude"] = longitude

        # ======================================
        # Queue camera capture logically
        # ======================================

        if pothole_detected:

            item["capture_status"] = "PENDING"

        # ======================================
        # Save sensor event
        # ======================================

        table.put_item(Item=item)

        # ======================================
        # Response
        # ======================================

        response_body = {
            "success": True,
            "event_id": event_id,
            "device_id": device_id,
            "distance_cm": float(distance),
            "detection_status": detection_status,
            "pothole_detected": pothole_detected,
            "capture_status": (
                "PENDING" if pothole_detected else None
            ),
            "message": "Sensor data processed successfully"
        }

        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json"
            },
            "body": json.dumps(response_body)
        }

    except Exception as e:

        print("ERROR:", str(e))

        return {
            "statusCode": 500,
            "headers": {
                "Content-Type": "application/json"
            },
            "body": json.dumps({
                "success": False,
                "error": "Unable to process sensor data"
            })
        }
