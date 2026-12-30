
import os
import uuid
import torch
import numpy as np
import mysql.connector
import psycopg2
from psycopg2.extras import RealDictCursor
import cv2

from PIL import Image
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename

from predict import UNet, create_heatmap_overlay


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
HEATMAP_FOLDER = os.path.join(BASE_DIR, "static", "heatmaps")

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "disaster_model_patch_500.pth"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(HEATMAP_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

device = torch.device("cpu")

PATCH_SIZE = 128
BATCH_SIZE = 1
MAX_IMAGE_SIDE = 1024
torch.set_num_threads(1)
cv2.setNumThreads(1)

CLASS_NAMES = [
    "Background",
    "No Damage",
    "Minor Damage",
    "Major Damage",
    "Destroyed"
]

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True,
    mmap=True
)

model = UNet().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
del checkpoint


# --------------------------------------------------
# DATABASE CONFIGURATION
# --------------------------------------------------

DATABASE_URL = os.environ.get("DATABASE_URL")

DB_CONFIG = {
    "host": "localhost",
    "user": os.environ.get("DB_USER", "root"),
    "password": os.environ.get("DB_PASSWORD"),
    "database": "disastershield_db"
}


def get_db_connection():

    if DATABASE_URL:
        return psycopg2.connect(DATABASE_URL)

    return mysql.connector.connect(**DB_CONFIG)


def get_dict_cursor(connection):

    if DATABASE_URL:
        return connection.cursor(
            cursor_factory=RealDictCursor
        )

    return connection.cursor(dictionary=True)


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

def initialize_database():

    if not DATABASE_URL:
        return

    connection = get_db_connection()
    cursor = connection.cursor()

    try:

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS damage_assessments (
                id BIGSERIAL PRIMARY KEY,
                filename TEXT NOT NULL,
                background_percent DOUBLE PRECISION,
                no_damage_percent DOUBLE PRECISION,
                minor_damage_percent DOUBLE PRECISION,
                major_damage_percent DOUBLE PRECISION,
                destroyed_percent DOUBLE PRECISION,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.commit()

    finally:
        cursor.close()
        connection.close()


initialize_database()


# --------------------------------------------------
# SAVE ASSESSMENT
# --------------------------------------------------

def save_assessment(filename, summary):

    connection = get_db_connection()
    cursor = connection.cursor()

    try:

        cursor.execute("""
            INSERT INTO damage_assessments (
                filename,
                background_percent,
                no_damage_percent,
                minor_damage_percent,
                major_damage_percent,
                destroyed_percent
            )
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (
            filename,
            summary["Background"],
            summary["No Damage"],
            summary["Minor Damage"],
            summary["Major Damage"],
            summary["Destroyed"]
        ))

        connection.commit()

    finally:
        cursor.close()
        connection.close()


# --------------------------------------------------
# FILE VALIDATION
# --------------------------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ["png", "jpg", "jpeg"]
    )


# --------------------------------------------------
# AI PREDICTION
# --------------------------------------------------

def limit_image_size(image_path):
    with Image.open(image_path) as image:
        if max(image.size) <= MAX_IMAGE_SIDE:
            return
        resized = image.convert("RGB")
    resized.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    resized.save(image_path)


def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image_array = np.array(image).astype(np.float32) / 255.0

    original_height, original_width = image_array.shape[:2]

    padded_height = (
        (original_height + PATCH_SIZE - 1) // PATCH_SIZE
    ) * PATCH_SIZE

    padded_width = (
        (original_width + PATCH_SIZE - 1) // PATCH_SIZE
    ) * PATCH_SIZE

    padded_image = np.zeros(
        (padded_height, padded_width, 3),
        dtype=np.float32
    )

    padded_image[:original_height, :original_width] = image_array

    prediction_map = np.zeros(
        (padded_height, padded_width),
        dtype=np.uint8
    )

    patches = []
    positions = []

    for y in range(0, padded_height, PATCH_SIZE):

        for x in range(0, padded_width, PATCH_SIZE):

            patch = padded_image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            patch = np.transpose(patch, (2, 0, 1))

            patches.append(patch)
            positions.append((y, x))

    with torch.inference_mode():

        for start in range(0, len(patches), BATCH_SIZE):

            batch_patches = patches[
                start:start + BATCH_SIZE
            ]

            batch = torch.tensor(
                np.array(batch_patches),
                dtype=torch.float32
            ).to(device)

            outputs = model(batch)

            predictions = torch.argmax(
                outputs,
                dim=1
            ).cpu().numpy()

            for i, prediction in enumerate(predictions):

                y, x = positions[start + i]

                prediction_map[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ] = prediction

    prediction_map = prediction_map[
        :original_height,
        :original_width
    ]

    total_pixels = prediction_map.size

    summary = {}

    for class_id, class_name in enumerate(CLASS_NAMES):

        count = np.sum(prediction_map == class_id)

        percentage = (count / total_pixels) * 100

        summary[class_name] = round(
            float(percentage),
            2
        )

    return summary, prediction_map


# --------------------------------------------------
# HEATMAP GENERATION
# --------------------------------------------------

def save_heatmap(image_path, prediction_map):

    original_image = Image.open(
        image_path
    ).convert("RGB")

    overlay = create_heatmap_overlay(
        original_image,
        prediction_map
    )

    filename = f"heatmap_{uuid.uuid4().hex}.png"

    output_path = os.path.join(
        HEATMAP_FOLDER,
        filename
    )

    cv2.imwrite(output_path, overlay)

    return f"/static/heatmaps/{filename}"


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/api/health")
def health():

    return jsonify({
        "status": "healthy",
        "model": "disaster_model_patch_500.pth"
    })


# --------------------------------------------------
# STATISTICS API
# --------------------------------------------------

@app.route("/api/statistics")
def statistics():

    connection = get_db_connection()
    cursor = get_dict_cursor(connection)

    try:

        cursor.execute("""
            SELECT
                COUNT(*) AS total_assessments,
                MAX(created_at) AS last_assessment,
                MAX(destroyed_percent) AS destroyed,
                MAX(major_damage_percent) AS major,
                MAX(minor_damage_percent) AS minor,
                MAX(no_damage_percent) AS no_damage
            FROM damage_assessments
        """)

        result = cursor.fetchone()

        if not result or result["total_assessments"] == 0:

            highest_category = "No Data"
            last_assessment = None

        else:

            damage_values = {
                "Destroyed": result["destroyed"] or 0,
                "Major Damage": result["major"] or 0,
                "Minor Damage": result["minor"] or 0,
                "No Damage": result["no_damage"] or 0
            }

            highest_category = max(
                damage_values,
                key=damage_values.get
            )

            last_assessment = result["last_assessment"]

            if last_assessment:
                last_assessment = last_assessment.isoformat()

        return jsonify({
            "total_assessments": result["total_assessments"],
            "last_assessment": last_assessment,
            "highest_damage_category": highest_category
        })

    finally:
        cursor.close()
        connection.close()


# --------------------------------------------------
# HISTORY API
# --------------------------------------------------

@app.route("/api/history")
def history():

    connection = get_db_connection()
    cursor = get_dict_cursor(connection)

    try:

        cursor.execute("""
            SELECT *
            FROM damage_assessments
            ORDER BY id DESC
        """)

        records = cursor.fetchall()

        for record in records:

            if record.get("created_at"):
                record["created_at"] = (
                    record["created_at"].isoformat()
                )

        return jsonify(records)

    finally:
        cursor.close()
        connection.close()


# --------------------------------------------------
# IMAGE UPLOAD AND PREDICTION API
# --------------------------------------------------

@app.route("/api/upload", methods=["POST"])
def upload_image():

    if "image" not in request.files:

        return jsonify({
            "error": "No image uploaded"
        }), 400

    file = request.files["image"]

    if file.filename == "":

        return jsonify({
            "error": "No file selected"
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "error": "Only PNG, JPG and JPEG files are allowed"
        }), 400

    original_filename = secure_filename(file.filename)

    filename = (
        uuid.uuid4().hex
        + "_"
        + original_filename
    )

    image_path = os.path.join(
        UPLOAD_FOLDER,
        filename
    )

    file.save(image_path)

    try:

        limit_image_size(image_path)
        summary, prediction_map = predict_image(image_path)

        heatmap_url = save_heatmap(
            image_path,
            prediction_map
        )

        save_assessment(
            filename,
            summary
        )

        return jsonify({
            "message": "Prediction completed successfully",
            "filename": filename,
            "damage_assessment": summary,
            "heatmap_url": heatmap_url,
            "database_status": "Saved successfully",
            "disclaimer": (
                "Experimental AI output. "
                "Not verified for real-world emergency decisions."
            )
        })

    except Exception as error:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": str(error)
        }), 500


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
