from flask import Flask, render_template, jsonify
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import math
import boto3

from botocore.config import Config

app = Flask(__name__)


# ==========================================
# AWS CONFIGURATION
# ==========================================

AWS_REGION = "ap-south-1"

DYNAMODB_TABLE = "ConfirmedPotholes"

S3_BUCKET = "pothole-camera-car001"

LOCAL_TIMEZONE = ZoneInfo("Asia/Kolkata")


dynamodb = boto3.resource(
    "dynamodb",
    region_name=AWS_REGION
)

table = dynamodb.Table(DYNAMODB_TABLE)

s3 = boto3.client(
    "s3",
    region_name=AWS_REGION,
    config=Config(signature_version="s3v4")
)


# ==========================================
# NUMERIC CONVERSION
# ==========================================

def to_float(value, default=None):

    try:

        if value is None:
            return default

        number = float(value)

        if not math.isfinite(number):
            return default

        return number

    except (TypeError, ValueError, OverflowError):

        return default


# ==========================================
# GPS VALIDATION
# ==========================================

def valid_gps(latitude, longitude):

    if latitude is None or longitude is None:
        return False

    if not -90 <= latitude <= 90:
        return False

    if not -180 <= longitude <= 180:
        return False

    if latitude == 0 and longitude == 0:
        return False

    return True


# ==========================================
# FORMAT TIMESTAMP IN IST
# ==========================================

def format_timestamp(timestamp):

    try:

        dt = datetime.fromisoformat(
            timestamp.replace("Z", "+00:00")
        )

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt.astimezone(
            LOCAL_TIMEZONE
        ).strftime("%d %b %Y, %I:%M:%S %p")

    except (ValueError, TypeError, AttributeError):

        return "Not available"


# ==========================================
# GENERATE S3 IMAGE URL
# ==========================================

def create_image_url(s3_key):

    if not s3_key:
        return None

    try:

        return s3.generate_presigned_url(

            "get_object",

            Params={
                "Bucket": S3_BUCKET,
                "Key": s3_key
            },

            ExpiresIn=3600
        )

    except Exception as error:

        app.logger.error(
            "Could not create image URL: %s",
            error
        )

        return None


# ==========================================
# LOAD POTHOLE RECORDS
# ==========================================

def load_potholes():

    potholes = []

    scan_kwargs = {}

    while True:

        response = table.scan(**scan_kwargs)

        for item in response.get("Items", []):

            # Only display positive YOLO detections.

            if item.get("status") != "DETECTED":
                continue

            latitude = to_float(
                item.get("latitude")
            )

            longitude = to_float(
                item.get("longitude")
            )

            location_status = item.get(
                "location_status",
                "UNLINKED"
            )

            has_location = (

                location_status == "SENSOR_GPS_LINKED"

                and valid_gps(latitude, longitude)
            )

            if not has_location:

                latitude = None

                longitude = None

            timestamp = item.get(
                "timestamp",
                ""
            )

            sensor_timestamp = item.get(
                "sensor_timestamp",
                ""
            )

            s3_key = item.get(
                "s3_key",
                ""
            )

            potholes.append({

                "id": item.get(
                    "event_id",
                    "N/A"
                ),

                "sensor_event_id": item.get(
                    "sensor_event_id",
                    "N/A"
                ),

                "timestamp": timestamp,

                "display_time": format_timestamp(
                    timestamp
                ),

                "sensor_time": format_timestamp(
                    sensor_timestamp
                ),

                "latitude": latitude,

                "longitude": longitude,

                "has_location": has_location,

                "location_status": location_status,

                "distance_cm": to_float(
                    item.get("distance_cm")
                ),

                "confidence": to_float(
                    item.get("confidence"),
                    0.0
                ),

                "image_url": create_image_url(
                    s3_key
                ),

                "status": item.get(
                    "status",
                    "DETECTED"
                ),

                "car_id": item.get(
                    "car_id",
                    "N/A"
                ),

                "s3_key": s3_key,

                "detection_count": int(
                    to_float(
                        item.get("detection_count"),
                        0
                    )
                )
            })

        last_key = response.get(
            "LastEvaluatedKey"
        )

        if not last_key:
            break

        scan_kwargs["ExclusiveStartKey"] = last_key

    potholes.sort(

        key=lambda item: item["timestamp"],

        reverse=True
    )

    return potholes


# ==========================================
# DASHBOARD STATISTICS
# ==========================================

def get_statistics(potholes):

    today = datetime.now(
        LOCAL_TIMEZONE
    ).date()

    detected_today = 0

    for pothole in potholes:

        try:

            dt = datetime.fromisoformat(
                pothole["timestamp"].replace(
                    "Z",
                    "+00:00"
                )
            )

            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)

            if dt.astimezone(
                LOCAL_TIMEZONE
            ).date() == today:

                detected_today += 1

        except (ValueError, TypeError, AttributeError):

            continue

    mapped_potholes = sum(

        1 for p in potholes

        if p["has_location"]
    )

    latest_detection = (

        potholes[0]["display_time"]

        if potholes

        else "Not available"
    )

    return {

        "total_potholes": len(potholes),

        "detected_today": detected_today,

        "mapped_potholes": mapped_potholes,

        "latest_detection": latest_detection
    }


# ==========================================
# DASHBOARD ROUTE
# ==========================================

@app.route("/")
def dashboard():

    try:

        potholes = load_potholes()

        database_error = False

    except Exception:

        app.logger.exception(
            "Failed to load dashboard data"
        )

        potholes = []

        database_error = True

    statistics = get_statistics(
        potholes
    )

    return render_template(

        "index.html",

        potholes=potholes,

        database_error=database_error,

        **statistics
    )


# ==========================================
# API ROUTE
# ==========================================

@app.route("/api/potholes")
def get_potholes():

    try:

        potholes = load_potholes()

        return jsonify({

            "success": True,

            "count": len(potholes),

            "statistics": get_statistics(
                potholes
            ),

            "potholes": potholes
        })

    except Exception:

        app.logger.exception(
            "Failed to load API data"
        )

        return jsonify({

            "success": False,

            "error": "Unable to load pothole records"

        }), 500


# ==========================================
# START FLASK
# ==========================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False
    )
