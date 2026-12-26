import time

import boto3
from botocore.exceptions import ClientError

from inference_worker import (
    BUCKET_NAME,
    REGION,
    table,
    process_image
)


POLL_INTERVAL_SECONDS = 30

PREFIX = "raw/CAR001/"

s3 = boto3.client(
    "s3",
    region_name=REGION
)


def already_processed(s3_key):

    import hashlib

    event_id = hashlib.sha256(
        f"{BUCKET_NAME}/{s3_key}".encode("utf-8")
    ).hexdigest()

    response = table.get_item(
        Key={"event_id": event_id},
        ConsistentRead=True
    )

    return "Item" in response


def find_new_images():

    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(
        Bucket=BUCKET_NAME,
        Prefix=PREFIX
    ):

        for obj in page.get("Contents", []):

            key = obj["Key"]

            if not key.lower().endswith(
                (".jpg", ".jpeg")
            ):
                continue

            if already_processed(key):
                continue

            yield key


def main():

    print("S3 pothole worker started.")

    print("Bucket:", BUCKET_NAME)

    print("Prefix:", PREFIX)

    print(
        "Checking for new images every",
        POLL_INTERVAL_SECONDS,
        "seconds."
    )

    while True:

        try:

            new_images = list(find_new_images())

            if not new_images:

                print("No new images found.")

            for key in new_images:

                try:

                    process_image(key)

                except ClientError as error:

                    print(
                        f"AWS error processing {key}: {error}"
                    )

                except Exception as error:

                    print(
                        f"Error processing {key}: {error}"
                    )

        except Exception as error:

            print("S3 scan failed:", error)

        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
