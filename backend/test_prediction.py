
import os
import torch
import numpy as np
from PIL import Image
from predict import UNet

device = torch.device("cpu")

MODEL_PATH = "models/disaster_model_patch_500.pth"
UPLOAD_FOLDER = "uploads"
PATCH_SIZE = 128
BATCH_SIZE = 4

CLASS_NAMES = [
    "Background",
    "No Damage",
    "Minor Damage",
    "Major Damage",
    "Destroyed"
]

# Load NEW model
checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model = UNet().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("New model loaded successfully!")

# Find latest uploaded image
image_files = [
    os.path.join(UPLOAD_FOLDER, f)
    for f in os.listdir(UPLOAD_FOLDER)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

if not image_files:
    raise FileNotFoundError("No uploaded image found!")

image_path = max(image_files, key=os.path.getmtime)

# Keep original image resolution
image = Image.open(image_path).convert("RGB")
image_array = np.asarray(image, dtype=np.float32) / 255.0

height, width = image_array.shape[:2]

# Pad image to multiples of 128
padded_height = ((height + 127) // 128) * 128
padded_width = ((width + 127) // 128) * 128

padded = np.zeros(
    (padded_height, padded_width, 3),
    dtype=np.float32
)

padded[:height, :width] = image_array

# Create patches
patches = []
positions = []

for y in range(0, padded_height, PATCH_SIZE):
    for x in range(0, padded_width, PATCH_SIZE):

        patch = padded[
            y:y + PATCH_SIZE,
            x:x + PATCH_SIZE
        ]

        patches.append(
            torch.from_numpy(
                patch.transpose(2, 0, 1).copy()
            )
        )

        positions.append((y, x))

# Predict patches in batches
prediction_map = np.zeros(
    (padded_height, padded_width),
    dtype=np.uint8
)

probability_sum = np.zeros(
    (5, padded_height, padded_width),
    dtype=np.float32
)

with torch.inference_mode():

    for start in range(0, len(patches), BATCH_SIZE):

        batch = torch.stack(
            patches[start:start + BATCH_SIZE]
        ).to(device)

        output = model(batch)
        probabilities = torch.softmax(output, dim=1)

        predictions = torch.argmax(output, dim=1)

        for i in range(len(batch)):

            y, x = positions[start + i]

            prediction_map[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] = predictions[i].cpu().numpy()

            probability_sum[
                :,
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] = probabilities[i].cpu().numpy()

# Remove padding
prediction_map = prediction_map[:height, :width]
probability_sum = probability_sum[:, :height, :width]

total_pixels = height * width

print("\nImage:", image_path)
print("Image dimensions:", width, "x", height)

print("\nPREDICTED DAMAGE DISTRIBUTION")

for class_id, class_name in enumerate(CLASS_NAMES):

    count = int(np.sum(prediction_map == class_id))
    percentage = count / total_pixels * 100

    print(f"{class_name}: {percentage:.2f}%")

print("\nAVERAGE CLASS PROBABILITIES")

average_probabilities = probability_sum.mean(axis=(1, 2))

for class_id, class_name in enumerate(CLASS_NAMES):
    print(
        f"{class_name}: "
        f"{average_probabilities[class_id]:.6f}"
    )

print("\nPredicted classes:",
      np.unique(prediction_map).tolist())

print("\nPrediction test completed!")
