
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

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
HEATMAP_FOLDER = os.path.join(
    BASE_DIR, "static", "heatmaps"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "disaster_model_patch_500.pth"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(HEATMAP_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Database Configuration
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
        return connection.cursor(cursor_factory=RealDictCursor)
    return connection.cursor(dictionary=True)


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
    return mysql.connector.connect(**DB_CONFIG)


# Save prediction results in MySQL
def save_assessment(filename, summary):

    connection = get_db_connection()
    cursor = connection.cursor()

    sql = """
        INSERT INTO damage_assessments (
            filename,
            background_percent,
            no_damage_percent,
            minor_damage_percent,
            major_damage_percent,
            destroyed_percent
        )
        VALUES (%s, %s, %s, %s, %s, %s)
    """

    values = (
        filename,
        summary["Background"]["percentage"],
        summary["No Damage"]["percentage"],
        summary["Minor Damage"]["percentage"],
        summary["Major Damage"]["percentage"],
        summary["Destroyed"]["percentage"]
    )

    try:
        cursor.execute(sql, values)
        connection.commit()
    finally:
        cursor.close()
        connection.close()


# Check image file type
def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in {"png", "jpg", "jpeg"}
    )


# AI prediction
def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image_array = (
        np.asarray(image, dtype=np.float32) / 255.0
    )

    height, width = image_array.shape[:2]

    padded_height = (
        (height + PATCH_SIZE - 1) // PATCH_SIZE
    ) * PATCH_SIZE

    padded_width = (
        (width + PATCH_SIZE - 1) // PATCH_SIZE
    ) * PATCH_SIZE

    padded = np.zeros(
        (padded_height, padded_width, 3),
        dtype=np.float32
    )

    padded[:height, :width] = image_array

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

    prediction_map = np.zeros(
        (padded_height, padded_width),
        dtype=np.uint8
    )

    with torch.inference_mode():

        for start in range(0, len(patches), BATCH_SIZE):

            batch = torch.stack(
                patches[start:start + BATCH_SIZE]
            ).to(device)

            output = model(batch)
            predictions = torch.argmax(output, dim=1)

            for i in range(len(batch)):

                y, x = positions[start + i]

                prediction_map[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ] = predictions[i].cpu().numpy()

    prediction_map = prediction_map[:height, :width]

    total_pixels = prediction_map.size
    summary = {}

    for class_id, class_name in CLASS_NAMES.items():

        count = int(np.sum(prediction_map == class_id))

        percentage = (
            count / total_pixels
        ) * 100

        summary[class_name] = {
            "pixels": count,
            "percentage": round(percentage, 2)
        }

    return summary, prediction_map


# Generate and save heatmap
def save_heatmap(image_path, prediction_map):

    original_image = np.asarray(
        Image.open(image_path).convert("RGB")
    )

    overlay = create_heatmap_overlay(
        original_image,
        prediction_map
    )

    heatmap_filename = (
        uuid.uuid4().hex + "_heatmap.png"
    )

    heatmap_path = os.path.join(
        HEATMAP_FOLDER,
        heatmap_filename
    )

    success = cv2.imwrite(heatmap_path, overlay)

    if not success:
        raise RuntimeError("Could not save heatmap image")

    return "/static/heatmaps/" + heatmap_filename


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Dashboard statistics
@app.route("/api/statistics")
def get_statistics():

    connection = get_db_connection()
    cursor = get_dict_cursor(connection)

    try:
        cursor.execute("""
            SELECT
                COUNT(*) AS total_assessments,
                MAX(created_at) AS last_assessment,
                MAX(destroyed_percent) AS highest_destroyed,
                MAX(major_damage_percent) AS highest_major,
                MAX(minor_damage_percent) AS highest_minor,
                MAX(no_damage_percent) AS highest_no_damage
            FROM damage_assessments
        """)

        result = cursor.fetchone()

        if result["total_assessments"] == 0:
            highest_category = "No Data"
        else:
            categories = {
                "Destroyed": result["highest_destroyed"] or 0,
                "Major Damage": result["highest_major"] or 0,
                "Minor Damage": result["highest_minor"] or 0,
                "No Damage": result["highest_no_damage"] or 0
            }

            highest_category = max(
                categories, key=categories.get
            )

        return jsonify({
            "total_assessments": result["total_assessments"],
            "last_assessment": (
                result["last_assessment"].isoformat()
                if result["last_assessment"] else None
            ),
            "highest_damage_category": highest_category
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500

    finally:
        cursor.close()
        connection.close()


# Prediction history
@app.route("/api/history")
def get_history():

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT * FROM damage_assessments
            ORDER BY id DESC
        """)

        records = cursor.fetchall()

        return jsonify(records)

    except Exception as error:
        return jsonify({"error": str(error)}), 500

    finally:
        cursor.close()
        connection.close()


# API health check
@app.route("/api/health")
def health():

    return jsonify({
        "status": "healthy",
        "message": "DisasterShield AI API is working",
        "model": "disaster_model_patch_500.pth"
    })


# Upload and assess satellite image
@app.route("/api/upload", methods=["POST"])
def upload_image():

    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": "Only PNG, JPG and JPEG allowed"
        }), 400

    filename = (
        uuid.uuid4().hex + "_"
        + secure_filename(file.filename)
    )

    image_path = os.path.join(
        UPLOAD_FOLDER, filename
    )

    try:
        file.save(image_path)

        # Run AI prediction
        summary, prediction_map = predict_image(image_path)

        # Generate heatmap
        heatmap_url = save_heatmap(
            image_path,
            prediction_map
        )

        # Save results in MySQL
        save_assessment(filename, summary)

        return jsonify({
            "message": "Prediction completed and saved in database",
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
        app.logger.exception("Upload or prediction error")

        return jsonify({
            "error": str(error)
        }), 500


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
