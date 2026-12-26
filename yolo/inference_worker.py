import argparse
import hashlib
import os
import tempfile
import uuid
import time

from datetime import datetime, timezone
from decimal import Decimal

import boto3
import cv2
import numpy as np
import torch

from botocore.exceptions import ClientError
from torchvision.ops import nms


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best.torchscript"
)

BUCKET_NAME = "pothole-camera-car001"

TABLE_NAME = "ConfirmedPotholes"

SENSOR_TABLE_NAME = "PotholeDetectionEvents"

REGION = "ap-south-1"

CAR_ID = "CAR001"

S3_PREFIX = f"raw/{CAR_ID}/"

IMAGE_SIZE = 512

CONFIDENCE_THRESHOLD = 0.25

NMS_IOU_THRESHOLD = 0.45

POLL_INTERVAL = 30

# Prototype freshness limit.
MAX_CAPTURE_DELAY_SECONDS = 30

DEVICE = torch.device("cpu")


# =====================================================
# AWS CLIENTS
# =====================================================

s3 = boto3.client(
    "s3",
    region_name=REGION
)

dynamodb = boto3.resource(
    "dynamodb",
    region_name=REGION
)

table = dynamodb.Table(TABLE_NAME)

sensor_table = dynamodb.Table(SENSOR_TABLE_NAME)


# =====================================================
# LOAD YOLO MODEL
# =====================================================

print("Loading YOLO model...")

model = torch.jit.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.eval()

print("YOLO model loaded successfully.")


# =====================================================
# EXTRACT SENSOR EVENT ID FROM S3 KEY
# =====================================================

def extract_sensor_event_id(s3_key):

    filename = os.path.basename(s3_key)

    event_id = os.path.splitext(filename)[0]

    try:

        return str(uuid.UUID(event_id))

    except (ValueError, TypeError):

        return None


# =====================================================
# RETRIEVE SENSOR EVENT
# =====================================================

def get_sensor_event(sensor_event_id):

    if not sensor_event_id:

        print("Legacy image: no sensor event ID.")

        return None

    response = sensor_table.get_item(
        Key={
            "event_id": sensor_event_id
        },
        ConsistentRead=True
    )

    item = response.get("Item")

    if not item:

        raise RuntimeError(
            f"Sensor event not found: {sensor_event_id}"
        )

    if item.get("device_id") != CAR_ID:

        raise RuntimeError("Sensor device ID mismatch")

    if item.get("detection_status") != "POTHOLE_CONFIRMED":

        raise RuntimeError("Sensor event is not confirmed")

    print("Sensor event retrieved successfully.")

    print("Sensor Event ID:", sensor_event_id)
    print("Latitude:", item.get("latitude"))
    print("Longitude:", item.get("longitude"))
    print("Distance:", item.get("distance_cm"))

    return item


# =====================================================
# VALIDATE SENSOR GPS AND EVENT AGE
# =====================================================

def get_location_data(sensor_event, uploaded_at):

    if not sensor_event:

        return {
            "location_status": "UNLINKED"
        }

    location = {}

    sensor_timestamp = sensor_event.get("timestamp")

    if sensor_timestamp:

        location["sensor_timestamp"] = sensor_timestamp

    if sensor_event.get("distance_cm") is not None:

        location["distance_cm"] = sensor_event["distance_cm"]

    try:

        sensor_time = datetime.fromisoformat(
            sensor_timestamp.replace("Z", "+00:00")
        )

        delay = (
            uploaded_at - sensor_time
        ).total_seconds()

        location["sensor_to_upload_seconds"] = Decimal(
            str(round(delay, 3))
        )

    except (ValueError, TypeError, AttributeError):

        location["location_status"] = "INVALID_TIMESTAMP"

        return location

    if delay < 0 or delay > MAX_CAPTURE_DELAY_SECONDS:

        location["location_status"] = "STALE_EVENT"

        print("WARNING: Sensor event is too old.")
        print("GPS will not be assigned to this image.")

        return location

    latitude = sensor_event.get("latitude")

    longitude = sensor_event.get("longitude")

    try:

        latitude = Decimal(str(latitude))
        longitude = Decimal(str(longitude))

        if not latitude.is_finite() or not longitude.is_finite():

            raise ValueError("Non-finite GPS")

        if not (-90 <= latitude <= 90):

            raise ValueError("Invalid latitude")

        if not (-180 <= longitude <= 180):

            raise ValueError("Invalid longitude")

        if latitude == 0 and longitude == 0:

            raise ValueError("Missing GPS fix")

    except (ValueError, ArithmeticError, TypeError):

        location["location_status"] = "GPS_UNAVAILABLE"

        return location

    location["latitude"] = latitude

    location["longitude"] = longitude

    location["location_status"] = "SENSOR_GPS_LINKED"

    return location


# =====================================================
# UPDATE SENSOR CAPTURE STATUS
# =====================================================

def mark_capture_complete(sensor_event_id, s3_key):

    if not sensor_event_id:

        return

    sensor_table.update_item(

        Key={
            "event_id": sensor_event_id
        },

        UpdateExpression=(
            "SET capture_status = :status, "
            "s3_key = :key, "
            "capture_verified_at = "
            "if_not_exists(capture_verified_at, :timestamp)"
        ),

        ConditionExpression=(
            "attribute_exists(event_id) AND "
            "device_id = :device AND "
            "detection_status = :confirmed AND "
            "(capture_status = :requested OR "
            "(capture_status = :status AND s3_key = :key))"
        ),

        ExpressionAttributeValues={

            ":status": "CAPTURED",

            ":requested": "CAPTURE_REQUESTED",

            ":confirmed": "POTHOLE_CONFIRMED",

            ":device": CAR_ID,

            ":key": s3_key,

            ":timestamp": datetime.now(
                timezone.utc
            ).isoformat()
        }
    )

    print("Sensor capture status updated to CAPTURED.")


# =====================================================
# PREPROCESS IMAGE
# =====================================================

def preprocess_image(image_path):

    image = cv2.imread(image_path)

    if image is None:

        raise RuntimeError(
            f"Cannot read image: {image_path}"
        )

    original_height, original_width = image.shape[:2]

    resized = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    normalized = rgb.astype(np.float32) / 255.0

    chw = np.transpose(
        normalized,
        (2, 0, 1)
    )

    batch = np.expand_dims(
        chw,
        axis=0
    )

    tensor = torch.from_numpy(batch).to(DEVICE)

    return tensor, original_width, original_height


# =====================================================
# YOLO INFERENCE
# =====================================================

def detect_potholes(image_path):

    tensor, original_width, original_height = (
        preprocess_image(image_path)
    )

    with torch.no_grad():

        output = model(tensor)

    if isinstance(output, (tuple, list)):

        output = output[0]

    if not isinstance(output, torch.Tensor):

        raise RuntimeError(
            f"Unexpected model output: {type(output)}"
        )

    predictions = output[0].detach().cpu()

    if predictions.ndim != 2:

        raise RuntimeError(
            f"Unexpected prediction shape: {predictions.shape}"
        )

    if predictions.shape[0] == 5:

        predictions = predictions.transpose(0, 1)

    if predictions.shape[1] != 5:

        raise RuntimeError(
            f"Expected 5 columns, got {predictions.shape}"
        )

    boxes = predictions[:, :4]

    scores = predictions[:, 4]

    finite = (

        torch.isfinite(boxes).all(dim=1)

        & torch.isfinite(scores)

        & (scores >= 0)

        & (scores <= 1)
    )

    boxes = boxes[finite]

    scores = scores[finite]

    if len(scores) == 0:

        return {

            "detected": False,

            "best_confidence": 0.0,

            "detections": []
        }

    best_confidence = float(scores.max().item())

    selected = scores >= CONFIDENCE_THRESHOLD

    boxes = boxes[selected]

    scores = scores[selected]

    if len(scores) == 0:

        return {

            "detected": False,

            "best_confidence": best_confidence,

            "detections": []
        }

    x_center = boxes[:, 0]

    y_center = boxes[:, 1]

    width = boxes[:, 2]

    height = boxes[:, 3]

    xyxy = torch.stack(

        [

            x_center - width / 2,

            y_center - height / 2,

            x_center + width / 2,

            y_center + height / 2

        ],

        dim=1
    )

    valid_boxes = (

        (xyxy[:, 2] > xyxy[:, 0])

        & (xyxy[:, 3] > xyxy[:, 1])
    )

    xyxy = xyxy[valid_boxes]

    scores = scores[valid_boxes]

    if len(scores) == 0:

        return {

            "detected": False,

            "best_confidence": best_confidence,

            "detections": []
        }

    keep = nms(

        xyxy,

        scores,

        NMS_IOU_THRESHOLD
    )

    xyxy = xyxy[keep]

    scores = scores[keep]

    scale_x = original_width / IMAGE_SIZE

    scale_y = original_height / IMAGE_SIZE

    detections = []

    for box, score in zip(xyxy, scores):

        x1, y1, x2, y2 = box.tolist()

        x1 = max(
            0,
            min(original_width, x1 * scale_x)
        )

        x2 = max(
            0,
            min(original_width, x2 * scale_x)
        )

        y1 = max(
            0,
            min(original_height, y1 * scale_y)
        )

        y2 = max(
            0,
            min(original_height, y2 * scale_y)
        )

        detections.append({

            "confidence": float(score.item()),

            "bbox": [

                round(x1, 2),

                round(y1, 2),

                round(x2, 2),

                round(y2, 2)
            ]
        })

    return {

        "detected": len(detections) > 0,

        "best_confidence": best_confidence,

        "detections": detections
    }


# =====================================================
# PROCESS ONE S3 IMAGE
# =====================================================

def process_image(s3_key):

    print("\n======================================")

    print(f"Processing s3://{BUCKET_NAME}/{s3_key}")

    print("======================================")

    # Preserve existing deterministic image ID.

    event_id = hashlib.sha256(

        f"{BUCKET_NAME}/{s3_key}".encode("utf-8")

    ).hexdigest()

    sensor_event_id = extract_sensor_event_id(s3_key)

    # Check for duplicate processing.

    existing = table.get_item(

        Key={"event_id": event_id},

        ConsistentRead=True
    )

    if "Item" in existing:

        print("Image already processed. Skipping inference.")

        # Recover if a previous run saved the inference
        # result but failed to update capture status.

        saved_item = existing["Item"]

        if sensor_event_id and (
            saved_item.get("sensor_event_id") == sensor_event_id
        ):

            sensor_event = get_sensor_event(sensor_event_id)

            if sensor_event.get("capture_status") == "CAPTURE_REQUESTED":

                mark_capture_complete(sensor_event_id, s3_key)

        return

    # Retrieve sensor information.

    sensor_event = get_sensor_event(sensor_event_id)

    # Read S3 upload timestamp.

    metadata = s3.head_object(

        Bucket=BUCKET_NAME,

        Key=s3_key
    )

    uploaded_at = metadata["LastModified"]

    location_data = get_location_data(

        sensor_event,

        uploaded_at
    )

    local_path = None

    try:

        with tempfile.NamedTemporaryFile(

            suffix=".jpg",

            delete=False

        ) as temp_file:

            local_path = temp_file.name

        # Download image from S3.

        s3.download_file(

            BUCKET_NAME,

            s3_key,

            local_path
        )

        print("Image downloaded successfully.")

        # Run YOLO inference.

        result = detect_potholes(local_path)

        detected = result["detected"]

        best_confidence = result["best_confidence"]

        detections = result["detections"]

        if detected:

            status = "DETECTED"

            print("POTHOLE DETECTED")

        else:

            status = "NO_POTHOLE"

            print("NO POTHOLE DETECTED")

        # Convert floats to DynamoDB Decimal.

        stored_detections = []

        for detection in detections:

            stored_detections.append({

                "confidence": Decimal(
                    str(detection["confidence"])
                ),

                "bbox": [

                    Decimal(str(value))

                    for value in detection["bbox"]
                ]
            })

        # Create final inference record.

        item = {

            "event_id": event_id,

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "image_uploaded_at": uploaded_at.isoformat(),

            "car_id": CAR_ID,

            "s3_bucket": BUCKET_NAME,

            "s3_key": s3_key,

            "status": status,

            "pothole_detected": detected,

            "confidence": Decimal(
                str(best_confidence)
            ),

            "detection_count": len(detections),

            "detections": stored_detections
        }

        if sensor_event_id:

            item["sensor_event_id"] = sensor_event_id

        item.update(location_data)

        # Save every processed image.

        try:

            table.put_item(

                Item=item,

                ConditionExpression=(
                    "attribute_not_exists(event_id)"
                )
            )

        except ClientError as error:

            if (
                error.response["Error"]["Code"]
                == "ConditionalCheckFailedException"
            ):

                print("Another worker already saved this image.")

                return

            raise

        print("\nDYNAMODB RECORD SAVED")

        print("Event ID:", event_id)

        print("Sensor Event ID:", sensor_event_id)

        print("Status:", status)

        print("Latitude:", item.get("latitude", "N/A"))

        print("Longitude:", item.get("longitude", "N/A"))

        print("Location status:", item["location_status"])

        print("Best confidence:", best_confidence)

        print("Detection count:", len(detections))

        # Update sensor capture status after successful processing.

        if sensor_event_id:

            mark_capture_complete(
                sensor_event_id,
                s3_key
            )

        print("IMAGE PROCESSING COMPLETE")

    finally:

        if local_path and os.path.exists(local_path):

            os.remove(local_path)


# =====================================================
# AUTOMATIC S3 MONITORING
# =====================================================

def watch_s3():

    print("\n======================================")

    print("ROADWATCH AUTOMATIC INFERENCE WORKER")

    print("======================================")

    print("Bucket:", BUCKET_NAME)

    print("Prefix:", S3_PREFIX)

    print("Polling interval:", POLL_INTERVAL, "seconds")

    paginator = s3.get_paginator("list_objects_v2")

    completed_keys = set()

    while True:

        try:

            pages = paginator.paginate(

                Bucket=BUCKET_NAME,

                Prefix=S3_PREFIX
            )

            for page in pages:

                for obj in page.get("Contents", []):

                    s3_key = obj["Key"]

                    if not s3_key.lower().endswith(
                        (".jpg", ".jpeg")
                    ):

                        continue

                    if s3_key in completed_keys:

                        continue

                    try:

                        process_image(s3_key)

                        completed_keys.add(s3_key)

                    except Exception as error:

                        print("IMAGE PROCESSING ERROR:", s3_key)

                        print(str(error))

                        # Failed images are retried
                        # during the next polling cycle.

        except Exception as error:

            print("S3 WATCH ERROR:", str(error))

        print(
            f"\nWaiting {POLL_INTERVAL} seconds "
            "for new images..."
        )

        time.sleep(POLL_INTERVAL)


# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(

        "--key",

        help="Process one S3 image"
    )

    group.add_argument(

        "--watch",

        action="store_true",

        help="Automatically monitor S3"
    )

    args = parser.parse_args()

    if args.watch:

        watch_s3()

    else:

        process_image(args.key)
