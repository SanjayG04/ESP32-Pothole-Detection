import json
import boto3
import uuid

from botocore.config import Config

# ==========================================
# Configuration
# ==========================================

BUCKET_NAME = "pothole-camera-car001"
REGION = "ap-south-1"

# ==========================================
# AWS clients
# ==========================================

s3 = boto3.client(
    "s3",
    region_name=REGION,
    config=Config(
        signature_version="s3v4",
        s3={"addressing_style": "virtual"}
    )
)

dynamodb = boto3.resource(
    "dynamodb",
    region_name=REGION
)

table = dynamodb.Table("PotholeDetectionEvents")


def response(status_code, body):

    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json"
        },
        "body": json.dumps(body)
    }


# ==========================================
# Lambda
# ==========================================

def lambda_handler(event, context):

    try:

        body = event.get("body")

        if isinstance(body, str):
            data = json.loads(body or "{}")

        elif isinstance(body, dict):
            data = body

        else:
            data = {}

        device_id = data.get("device_id", "CAR001")
        event_id = data.get("event_id")

        # Validate event ID

        if not event_id:

            return response(400, {
                "success": False,
                "error": "event_id is required"
            })

        try:
            event_id = str(uuid.UUID(event_id))

        except (ValueError, TypeError, AttributeError):

            return response(400, {
                "success": False,
                "error": "Invalid event ID"
            })

        # ==========================================
        # Retrieve original sensor event
        # ==========================================

        result = table.get_item(
            Key={"event_id": event_id},
            ConsistentRead=True
        )

        sensor_event = result.get("Item")

        if not sensor_event:

            return response(404, {
                "success": False,
                "error": "Sensor event not found"
            })

        if sensor_event.get("device_id") != device_id:

            return response(400, {
                "success": False,
                "error": "Device ID mismatch"
            })

        if (
            sensor_event.get("detection_status")
            != "POTHOLE_CONFIRMED"
        ):

            return response(400, {
                "success": False,
                "error": "Sensor event is not confirmed"
            })

        if (
            sensor_event.get("capture_status")
            != "CAPTURE_REQUESTED"
        ):

            return response(409, {
                "success": False,
                "error": "Event has not been claimed"
            })

        # ==========================================
        # Create image key using sensor event ID
        # ==========================================

        object_key = (
            f"raw/{device_id}/{event_id}.jpg"
        )

        # ==========================================
        # Generate presigned upload URL
        # ==========================================

        upload_url = s3.generate_presigned_url(
            ClientMethod="put_object",

            Params={
                "Bucket": BUCKET_NAME,
                "Key": object_key,
                "ContentType": "image/jpeg"
            },

            ExpiresIn=300
        )

        print("Sensor Event:", event_id)
        print("S3 Object:", object_key)

        return response(200, {

            "success": True,

            "event_id": event_id,

            "device_id": device_id,

            "upload_url": upload_url,

            "object_key": object_key

        })

    except Exception as error:

        print("ERROR:", str(error))

        return response(500, {

            "success": False,

            "error": "Unable to generate upload URL"

        })