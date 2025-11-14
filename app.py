import os, base64, json
from datetime import datetime
from flask import Flask, render_template, request
from model import MRIClassifier
from face_recognition_system import FaceDB

APP_UPLOAD = "static/uploads"
FACE_NAME = "captured.jpg"
MRI_NAME  = "mri.jpg"

app = Flask(__name__, static_url_path="/static")
os.makedirs(APP_UPLOAD, exist_ok=True)

with open("patient_data.json","r",encoding="utf-8") as f:
    PATIENTS = json.load(f)

face_db = FaceDB(base_dir="static/face_database")
mri = MRIClassifier(weights_path="static/models/mri_classifier.pth")

def save_data_url(data_url:str, out_path:str):
    _, b64 = data_url.split(",", 1)
    with open(out_path, "wb") as f:
        f.write(base64.b64decode(b64))

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", result=None)

@app.route("/predict", methods=["POST"])
def predict():
    # face from file or webcam (data URL)
    face_file = request.files.get("face_image")
    face_data = request.form.get("face_image_data","")
    face_path = ""

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if face_file and face_file.filename:
        face_path = os.path.join(APP_UPLOAD, f"{ts}_{FACE_NAME}")
        face_file.save(face_path)
    elif face_data.startswith("data:image"):
        face_path = os.path.join(APP_UPLOAD, f"{ts}_{FACE_NAME}")
        save_data_url(face_data, face_path)

    # MRI is required
    mri_file = request.files.get("mri_image")
    if not mri_file or not mri_file.filename:
        return render_template("index.html", result={"error":"Please upload an MRI image."})
    mri_path = os.path.join(APP_UPLOAD, f"{ts}_{MRI_NAME}")
    mri_file.save(mri_path)

    is_auth, person_key = (False, None)
    if face_path:
        try:
            is_auth, person_key = face_db.match(face_path)
        except Exception:
            is_auth, person_key = (False, None)

    tumor, conf = mri.predict(mri_path)

    details = PATIENTS.get(person_key) if (is_auth and person_key) else None
    result = {
        "face_status": (f" {details['name']}" if details else ""),
        "data_found": bool(details),
        "details": details,
        "tumor_type": tumor,
        "confidence": f"{conf:.1f}%",
        "face_preview": face_path.replace("\\","/") if face_path else "",
        "mri_preview": mri_path.replace("\\","/")
    }
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
