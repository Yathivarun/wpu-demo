from flask import Flask, render_template, request, jsonify, redirect
import os
import base64
import requests
from io import BytesIO
from PIL import Image
from dataclasses import asdict
from models.face_encoder import FaceEncoder
from utils.db_ops import insert_identity, identity_exists, match_embedding
from db.identity import Identity

app = Flask(__name__)
app.secret_key = 'secret'
IMAGE_DIR = "static/faces"
FACE_SWAPPER_URL = "http://localhost:8000/identity"

# Initialize models
face_encoder = FaceEncoder()

def get_identity_image_groups():
    files = [f for f in os.listdir(IMAGE_DIR) if f.endswith(".jpg")]
    groups = {}

    for file in files:
        identity, pose = file.split("_")
        if identity not in groups:
            groups[identity] = {"timestamp": 0, "images": {}}
        path = os.path.join(IMAGE_DIR, file)
        groups[identity]["images"][pose.split(".")[0]] = file
        groups[identity]["timestamp"] = max(groups[identity]["timestamp"], os.path.getmtime(path))

    sorted_identities = sorted(groups.items(), key=lambda x: x[1]["timestamp"], reverse=True)

    # Add identity existence and presentation info from DB
    for identity_id, data in groups.items():
        pres = identity_exists(identity_id)
        data["exists"] = bool(pres)
        data["current_presentation"] = pres

    return sorted_identities

@app.route("/")
def index():
    identities = get_identity_image_groups()
    return render_template("dynamic.html", identities=identities)

@app.route("/submit/<identity_id>", methods=["POST"])
def submit_identity(identity_id):
    data = request.get_json()
    presentation = data.get("presentation")
    overwrite = data.get("overwrite", False)

    existing = identity_exists(identity_id)
    if existing and not overwrite:
        return jsonify({"error": f"'{identity_id}' exists. Use overwrite."}), 400

    try:
        fv = face_encoder.get_embedding(os.path.join(IMAGE_DIR, f"{identity_id}_FV.jpg"))
        lv = face_encoder.get_embedding(os.path.join(IMAGE_DIR, f"{identity_id}_LV.jpg"))
        rv = face_encoder.get_embedding(os.path.join(IMAGE_DIR, f"{identity_id}_RV.jpg"))
        insert_identity(identity_id, presentation, fv, lv, rv)
        
        # Send to face swapper service
        identity = Identity(id=identity_id, facial_presentation=presentation, embeddings={
            "front": fv.tolist(),
            "left": lv.tolist(),
            "right": rv.tolist()
        })
        response = requests.post(FACE_SWAPPER_URL, json=asdict(identity))
        if response.status_code != 200:
            return jsonify({"error": f"Face swapper service error: {response.text}"}), 500
        
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/submit-all", methods=["POST"])
def submit_all_identities():
    identities = request.get_json()  # Expects a dict of {identity_id: {presentation, overwrite}}

    results = {}
    for identity_id, meta in identities.items():
        try:
            existing = identity_exists(identity_id)
            if existing and not meta.get("overwrite", False):
                results[identity_id] = f"Exists (not overwritten)"
                continue

            fv = face_encoder.get_embedding(os.path.join(IMAGE_DIR, f"{identity_id}_FV.jpg"))
            lv = face_encoder.get_embedding(os.path.join(IMAGE_DIR, f"{identity_id}_LV.jpg"))
            rv = face_encoder.get_embedding(os.path.join(IMAGE_DIR, f"{identity_id}_RV.jpg"))
            insert_identity(identity_id, meta["presentation"], fv, lv, rv)
            
            # Send to face swapper service
            identity = Identity(id=identity_id, facial_presentation=meta["presentation"], embeddings={
                "front": fv.tolist(),
                "left": lv.tolist(),
                "right": rv.tolist()
            })
            response = requests.post(FACE_SWAPPER_URL, json=asdict(identity))
            if response.status_code != 200:
                return jsonify({"error": f"Face swapper service error: {response.text}"}), 500
            
            results[identity_id] = "Success"
        except Exception as e:
            results[identity_id] = f"Error: {str(e)}"

    return jsonify(results)

@app.route("/images")
def get_images():
    identities = get_identity_image_groups()
    return jsonify(identities)

@app.route("/face-swap", methods=["POST"])
def face_swap():
    try:
        # Parse input
        if 'face' not in request.files:
            return jsonify({"error": "Missing face image"}), 400

        face_file = request.files['face']
        current_scene_id = request.form.get("current_scene_id")
        next_scene_id = request.form.get("next_scene_id")

        if not current_scene_id or not next_scene_id:
            return jsonify({"error": "Missing scene IDs"}), 400

        # Read image into memory
        image_bytes = face_file.read()

        # Get embedding directly from bytes (no disk write)
        face_image = Image.open(BytesIO(image_bytes))
        # image = PIL.ImageOps.exif_transpose(image)
        face_image = face_image.convert("RGB")
        
        # Save the face image to a temporary location if needed
        face_image.save("temp_face.jpg")  # Uncomment if you need to save temporarily
        
        face_embedding = face_encoder.encode(face_image)  # Or np array depending on your function

        # Match in DB using cosine similarity
        matched_identity_id = match_embedding(face_embedding)
        
        print(f"Matched identity ID: {matched_identity_id}")

        if matched_identity_id is None:
            return jsonify({"error": "No match found"}), 404

        # Read matching images from disk
        static_path = "images/swapped_scenes"
        current_filename = f"{matched_identity_id}_{current_scene_id}.jpg"
        next_filename = f"{matched_identity_id}_{next_scene_id}.jpg"

        current_path = os.path.join(static_path, current_filename)
        next_path = os.path.join(static_path, next_filename)

        # if not os.path.exists(current_path):
        #     return jsonify({"error": f"Image not found: {current_filename}"}), 404
        # if not os.path.exists(next_path):
        #     return jsonify({"error": f"Image not found: {next_filename}"}), 404

        if os.path.exists(current_path):
            with open(current_path, "rb") as f1:
                current_img_b64 = base64.b64encode(f1.read()).decode('utf-8')
        else:
            current_img_b64 = base64.b64encode(b"").decode('utf-8')
            
        if os.path.exists(next_path):
            with open(next_path, "rb") as f2:
                next_img_b64 = base64.b64encode(f2.read()).decode('utf-8')
        else:
            next_img_b64 = base64.b64encode(b"").decode('utf-8')

        return jsonify({
            "identity_id": matched_identity_id,
            "current_face_swapped_scene": current_img_b64,
            "next_face_swapped_scene": next_img_b64
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
