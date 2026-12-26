import torch

import cv2
import numpy as np

MODEL_PATH = "models/best.torchscript"
IMAGE_PATH = "test_image.jpg"
IMAGE_SIZE = 512

device = torch.device("cpu")

print("Loading model...")
model = torch.jit.load(MODEL_PATH, map_location=device)
model.eval()

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise RuntimeError(f"Cannot read image: {IMAGE_PATH}")

original_height, original_width = image.shape[:2]

print("Original image:", image.shape)

# Diagnostic preprocessing only.
# We will verify whether the model requires letterboxing.
image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = image.astype(np.float32) / 255.0
image = np.transpose(image, (2, 0, 1))
image = np.expand_dims(image, axis=0)

tensor = torch.from_numpy(image).to(device)

print("Input tensor:", tuple(tensor.shape))

with torch.no_grad():
    output = model(tensor)

if isinstance(output, (tuple, list)):
    output = output[0]

if not isinstance(output, torch.Tensor):
    raise TypeError(f"Unexpected output type: {type(output)}")

print("Output shape:", tuple(output.shape))

# Expected diagnostic output: (1, 5, 5376)
predictions = output[0].detach().cpu()

if predictions.ndim != 2:
    raise RuntimeError(f"Unexpected prediction dimensions: {predictions.shape}")

# Convert (5, 5376) to (5376, 5) if necessary.
if predictions.shape[0] == 5:
    predictions = predictions.transpose(0, 1)

print("\nFirst 10 raw predictions:")
print(predictions[:10])

print("\nValue ranges for each output column:")

for column in range(predictions.shape[1]):
    values = predictions[:, column]

    print(
        f"Column {column}: "
        f"min={values.min().item():.6f}, "
        f"max={values.max().item():.6f}, "
        f"mean={values.mean().item():.6f}"
    )

# Diagnostic only: do not treat these as confirmed detections yet.
if predictions.shape[1] == 5:
    fifth_column = predictions[:, 4]

    print("\nFifth-column values above common thresholds:")

    for threshold in [0.1, 0.25, 0.5, 0.75]:
        count = (fifth_column > threshold).sum().item()
        print(f"> {threshold}: {count}")

print("\nPrediction inspection completed.")
