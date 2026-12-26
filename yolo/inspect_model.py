import torch
import cv2
import numpy as np

MODEL_PATH = "/home/ubuntu/pothole-yolo/models/best.torchscript"
IMAGE_PATH = "/home/ubuntu/pothole-yolo/test_image.jpg"

device = torch.device("cpu")

print("Loading model...")

model = torch.jit.load(
    MODEL_PATH,
    map_location=device
)

model.eval()

print("Model loaded successfully.")

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise RuntimeError(f"Cannot read image: {IMAGE_PATH}")

print("Original image shape:", image.shape)

# Initial diagnostic only: resize to 640x640.
# We'll adjust preprocessing if the model requires letterboxing.
image = cv2.resize(image, (512, 512))

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

image = image.astype(np.float32) / 255.0

image = np.transpose(image, (2, 0, 1))
image = np.expand_dims(image, axis=0)

tensor = torch.from_numpy(image).to(device)

print("Input tensor shape:", tuple(tensor.shape))

with torch.no_grad():
    output = model(tensor)

def describe(value, name="output"):
    if isinstance(value, torch.Tensor):
        print(
            name,
            "shape =", tuple(value.shape),
            "dtype =", value.dtype
        )
    elif isinstance(value, (list, tuple)):
        print(name, "is", type(value).__name__, "length =", len(value))
        for i, item in enumerate(value):
            describe(item, f"{name}[{i}]")
    elif isinstance(value, dict):
        print(name, "is dict with keys:", list(value.keys()))
        for key, item in value.items():
            describe(item, f"{name}[{key}]")
    else:
        print(name, "type =", type(value).__name__)

describe(output)
