import time
from pathlib import Path
import csv

import cv2
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision.ops import nms, box_iou


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "models/best.torchscript"

IMAGE_DIR = BASE / "dataset/valid/images"
LABEL_DIR = BASE / "dataset/valid/labels"

OUTPUT = BASE / "evaluation_results"
OUTPUT.mkdir(exist_ok=True)

SAMPLES = OUTPUT / "sample_predictions"
SAMPLES.mkdir(exist_ok=True)

IMAGE_SIZE = 512
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45

# Lower threshold for precision-recall and AP
AP_CONF_THRESHOLD = 0.001

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading TorchScript model...")

model = torch.jit.load(
    str(MODEL_PATH),
    map_location="cpu"
)

model.eval()

print("Model loaded successfully.")


# ==========================================
# READ GROUND TRUTH LABELS
# ==========================================

def read_labels(path, width, height):

    boxes = []

    if not path.exists():
        raise FileNotFoundError(path)

    for line in path.read_text().splitlines():

        if not line.strip():
            continue

        cls, x, y, w, h = map(
            float, line.split()
        )

        if cls != 0:
            raise ValueError(
                f"Unexpected class in {path}"
            )

        boxes.append([
            (x - w / 2) * width,
            (y - h / 2) * height,
            (x + w / 2) * width,
            (y + h / 2) * height
        ])

    return torch.tensor(
        boxes, dtype=torch.float32
    ).reshape(-1, 4)


# ==========================================
# MODEL PREDICTION
# ==========================================

def predict(image):

    height, width = image.shape[:2]

    resized = cv2.resize(
        image, (IMAGE_SIZE, IMAGE_SIZE)
    )

    rgb = cv2.cvtColor(
        resized, cv2.COLOR_BGR2RGB
    )

    normalized = rgb.astype(np.float32) / 255.0

    tensor = torch.from_numpy(
        normalized.transpose(2, 0, 1)
    ).unsqueeze(0)

    start = time.perf_counter()

    with torch.inference_mode():
        output = model(tensor)

    inference_ms = (
        time.perf_counter() - start
    ) * 1000

    if isinstance(output, (tuple, list)):
        output = output[0]

    pred = output[0].detach().cpu()

    if pred.ndim != 2:
        raise RuntimeError(
            f"Unexpected output: {pred.shape}"
        )

    if pred.shape[0] == 5:
        pred = pred.transpose(0, 1)

    if pred.shape[1] != 5:
        raise RuntimeError(
            f"Unexpected output: {pred.shape}"
        )

    boxes = pred[:, :4]
    scores = pred[:, 4]

    valid = (
        torch.isfinite(boxes).all(dim=1)
        & torch.isfinite(scores)
        & (scores >= AP_CONF_THRESHOLD)
        & (scores <= 1)
    )

    boxes = boxes[valid]
    scores = scores[valid]

    x, y, w, h = boxes.T

    boxes = torch.stack([
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    ], dim=1)

    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
    )

    boxes = boxes[valid]
    scores = scores[valid]

    keep = nms(
        boxes,
        scores,
        NMS_THRESHOLD
    )

    boxes = boxes[keep]
    scores = scores[keep]

    boxes[:, [0, 2]] *= width / IMAGE_SIZE
    boxes[:, [1, 3]] *= height / IMAGE_SIZE

    boxes[:, [0, 2]].clamp_(0, width)
    boxes[:, [1, 3]].clamp_(0, height)

    return boxes, scores, inference_ms


# ==========================================
# MATCH PREDICTIONS WITH GROUND TRUTH
# ==========================================

def match_predictions(boxes, scores, truth):

    matches = np.zeros(
        (len(boxes), len(IOU_THRESHOLDS)),
        dtype=bool
    )

    if len(boxes) == 0 or len(truth) == 0:
        return matches

    overlaps = box_iou(
        boxes, truth
    ).numpy()

    order = torch.argsort(
        scores, descending=True
    ).tolist()

    for j, threshold in enumerate(IOU_THRESHOLDS):

        used = set()

        for i in order:

            available = [
                k for k in range(len(truth))
                if k not in used
            ]

            if not available:
                break

            best = max(
                available,
                key=lambda k: overlaps[i, k]
            )

            if overlaps[i, best] >= threshold:

                matches[i, j] = True
                used.add(best)

    return matches


# ==========================================
# WARM-UP
# ==========================================

print("Warming up model...")

with torch.inference_mode():

    for _ in range(5):
        model(torch.zeros(
            1, 3, IMAGE_SIZE, IMAGE_SIZE
        ))


# ==========================================
# EVALUATE VALIDATION DATASET
# ==========================================

images = sorted([
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in (
        ".jpg", ".jpeg", ".png"
    )
])

if not images:
    raise RuntimeError("No validation images found.")

print("Validation images:", len(images))

all_scores = []
all_matches = []

inference_times = []
total_times = []

total_ground_truth = 0

image_tp = 0
image_tn = 0
image_fp = 0
image_fn = 0

rows = []

for index, image_path in enumerate(images, 1):

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Cannot read {image_path}"
        )

    height, width = image.shape[:2]

    label_path = (
        LABEL_DIR / (image_path.stem + ".txt")
    )

    truth = read_labels(
        label_path, width, height
    )

    total_ground_truth += len(truth)

    start = time.perf_counter()

    boxes, scores, inference_ms = predict(image)

    total_ms = (
        time.perf_counter() - start
    ) * 1000

    inference_times.append(inference_ms)
    total_times.append(total_ms)

    matches = match_predictions(
        boxes, scores, truth
    )

    all_scores.extend(scores.tolist())
    all_matches.extend(matches.tolist())

    selected = scores >= CONF_THRESHOLD

    final_boxes = boxes[selected]
    final_scores = scores[selected]

    actual_positive = len(truth) > 0
    predicted_positive = len(final_boxes) > 0

    if actual_positive and predicted_positive:
        image_tp += 1

    elif not actual_positive and predicted_positive:
        image_fp += 1

    elif actual_positive and not predicted_positive:
        image_fn += 1

    else:
        image_tn += 1

    rows.append([
        image_path.name,
        len(truth),
        len(final_boxes),
        round(inference_ms, 3),
        round(total_ms, 3)
    ])

    # Save 15 sample predictions
    if index <= 15:

        sample = image.copy()

        # Blue: ground truth
        for box in truth:

            x1, y1, x2, y2 = map(
                int, box.tolist()
            )

            cv2.rectangle(
                sample,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

        # Green: model prediction
        for box, score in zip(
            final_boxes, final_scores
        ):

            x1, y1, x2, y2 = map(
                int, box.tolist()
            )

            cv2.rectangle(
                sample,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                sample,
                f"Pothole {score:.2f}",
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        cv2.imwrite(
            str(SAMPLES / image_path.name),
            sample
        )

    print(
        f"[{index}/{len(images)}] "
        f"{image_path.name} | "
        f"GT: {len(truth)} | "
        f"Pred: {len(final_boxes)} | "
        f"Inference: {inference_ms:.2f} ms",
        flush=True
    )


# ==========================================
# CALCULATE DETECTION METRICS
# ==========================================

if total_ground_truth == 0:
    raise RuntimeError(
        "Dataset contains no ground truth boxes."
    )

scores = np.asarray(all_scores)

matches = np.asarray(
    all_matches, dtype=bool
).reshape(-1, len(IOU_THRESHOLDS))

order = np.argsort(
    -scores, kind="stable"
)

scores = scores[order]
matches = matches[order]

selected = scores >= CONF_THRESHOLD

tp = int(matches[selected, 0].sum())

fp = int(selected.sum()) - tp

fn = total_ground_truth - tp

precision = tp / max(tp + fp, 1)
recall = tp / total_ground_truth

f1 = (
    2 * precision * recall
    / max(precision + recall, 1e-12)
)


# ==========================================
# AVERAGE PRECISION
# ==========================================

ap_values = []

recall_grid = np.linspace(0, 1, 101)

pr_curve = np.zeros_like(recall_grid)

for j in range(len(IOU_THRESHOLDS)):

    cumulative_tp = np.cumsum(matches[:, j])

    cumulative_fp = np.cumsum(
        ~matches[:, j]
    )

    recall_curve = (
        cumulative_tp / total_ground_truth
    )

    precision_curve = cumulative_tp / np.maximum(
        cumulative_tp + cumulative_fp, 1
    )

    interpolated = np.array([

        precision_curve[
            recall_curve >= r
        ].max()

        if np.any(recall_curve >= r)

        else 0.0

        for r in recall_grid
    ])

    ap_values.append(
        float(interpolated.mean())
    )

    if j == 0:
        pr_curve = interpolated

map50 = ap_values[0]
map5095 = float(np.mean(ap_values))


# ==========================================
# FINAL RESULTS
# ==========================================

avg_inference = float(
    np.mean(inference_times)
)

avg_total = float(
    np.mean(total_times)
)

fps = 1000 / avg_inference

image_accuracy = (
    image_tp + image_tn
) / len(images)

results = {
    "Validation images": len(images),
    "Ground truth potholes": total_ground_truth,
    "True positive boxes": tp,
    "False positive boxes": fp,
    "False negative boxes": fn,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "mAP@0.5": map50,
    "mAP@0.5:0.95": map5095,
    "Image-level accuracy": image_accuracy,
    "Average inference time (ms)": avg_inference,
    "Minimum inference time (ms)": min(inference_times),
    "Maximum inference time (ms)": max(inference_times),
    "Average local processing (ms)": avg_total,
    "Model-only FPS": fps,
    "Image TP": image_tp,
    "Image FP": image_fp,
    "Image FN": image_fn,
    "Image TN": image_tn
}

print("\n" + "=" * 45)
print("ROADWATCH MODEL EVALUATION RESULTS")
print("=" * 45)

with open(OUTPUT / "metrics.txt", "w") as file:

    for name, value in results.items():

        line = f"{name}: {value:.4f}"

        print(line)
        file.write(line + "\n")

with open(
    OUTPUT / "metrics.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(["Metric", "Value"])

    writer.writerows(results.items())

with open(
    OUTPUT / "per_image_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Image",
        "Ground Truth",
        "Predicted Boxes",
        "Inference Time (ms)",
        "Processing Time (ms)"
    ])

    writer.writerows(rows)


# ==========================================
# GRAPH 1: PERFORMANCE METRICS
# ==========================================

names = [
    "Precision",
    "Recall",
    "F1",
    "mAP50",
    "mAP50-95"
]

values = [
    precision,
    recall,
    f1,
    map50,
    map5095
]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    names,
    np.asarray(values) * 100,
    color="steelblue"
)

plt.ylim(0, 110)
plt.ylabel("Performance (%)")
plt.title("RoadWatch Model Performance")

for bar, value in zip(bars, values):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        f"{value * 100:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    OUTPUT / "model_performance.png",
    dpi=300
)

plt.close()


# ==========================================
# GRAPH 2: PRECISION-RECALL CURVE
# ==========================================

plt.figure(figsize=(6, 5))

plt.plot(
    recall_grid,
    pr_curve,
    linewidth=2,
    label=f"AP50 = {map50:.3f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision-Recall Curve (IoU 0.50)")

plt.xlim(0, 1)
plt.ylim(0, 1.05)

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "precision_recall_curve.png",
    dpi=300
)

plt.close()


# ==========================================
# GRAPH 3: F1-CONFIDENCE CURVE
# ==========================================

thresholds = np.linspace(0, 1, 101)
f1_values = []

for threshold in thresholds:

    selected = scores >= threshold

    current_tp = matches[selected, 0].sum()

    current_fp = selected.sum() - current_tp

    current_fn = total_ground_truth - current_tp

    current_f1 = (
        2 * current_tp / max(
            2 * current_tp
            + current_fp
            + current_fn,
            1
        )
    )

    f1_values.append(current_f1)

plt.figure(figsize=(6, 5))

plt.plot(thresholds, f1_values)

plt.axvline(
    CONF_THRESHOLD,
    linestyle="--",
    label="Deployed threshold: 0.25"
)

plt.xlabel("Confidence Threshold")
plt.ylabel("F1-Score")
plt.title("F1-Confidence Curve")
plt.ylim(0, 1.05)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "f1_curve.png",
    dpi=300
)

plt.close()


# ==========================================
# GRAPH 4: IMAGE CONFUSION MATRIX
# ==========================================

matrix = np.array([
    [image_tp, image_fn],
    [image_fp, image_tn]
])

plt.figure(figsize=(6, 5))

plt.imshow(matrix, cmap="Blues")
plt.colorbar()

labels = ["Pothole", "No Pothole"]

plt.xticks([0, 1], labels)
plt.yticks([0, 1], labels)

for i in range(2):

    for j in range(2):

        plt.text(
            j, i,
            str(matrix[i, j]),
            ha="center",
            va="center",
            fontsize=15,
            color=(
                "white"
                if matrix[i, j] > matrix.max() / 2
                else "black"
            )
        )

plt.xlabel("Predicted Condition")
plt.ylabel("Actual Condition")

plt.title("Image-Level Confusion Matrix")

plt.tight_layout()

plt.savefig(
    OUTPUT / "confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================
# GRAPH 5: INFERENCE TIME
# ==========================================

plt.figure(figsize=(9, 4))

plt.plot(
    inference_times,
    linewidth=0.8,
    label="Inference time"
)

plt.axhline(
    avg_inference,
    linestyle="--",
    color="red",
    label=f"Average: {avg_inference:.2f} ms"
)

plt.xlabel("Validation Image")
plt.ylabel("Inference Time (ms)")
plt.title("YOLO Model Inference Performance")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "inference_time.png",
    dpi=300
)

plt.close()

print("\nEvaluation completed successfully.")
print("Results saved in:", OUTPUT)
