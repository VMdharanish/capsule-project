import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
from PIL import Image
import time
from fpdf import FPDF
import os
import qrcode
import sqlite3
import numpy as np

st.set_page_config(layout="wide")
st.title("🩺 Capsule AI - Doctor Dashboard")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "disease_model.pth"
SAVE_FOLDER = "reports"
DB_NAME = "capsule_ai.db"

os.makedirs(SAVE_FOLDER, exist_ok=True)

# =========================
# DATABASE INIT
# =========================
def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT UNIQUE,
            name TEXT,
            age INTEGER,
            gender TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            disease TEXT,
            confidence REAL,
            organ TEXT,
            timestamp TEXT,
            image_path TEXT,
            image_blob BLOB
        )
    """)

    conn.commit()
    conn.close()

init_db()

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_names = checkpoint["class_names"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return model, class_names

model, classes = load_model()

organ_map = {
    "ulcerative-colitis": "Colon",
    "polyps": "Colon",
    "dyed-resection-margins": "Colon",
    "esophagitis": "Esophagus",
    "barretts": "Esophagus",
    "z-line": "Esophagus",
    "bleeding": "GI Tract",
    "normal": "GI Tract"
}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# SIDEBAR
# =========================
st.sidebar.header("⚙ Settings")

confidence_threshold = st.sidebar.slider("Confidence Threshold (%)", 50, 99, 80)

patient_id = st.sidebar.text_input("Patient ID", "P001")

st.sidebar.header("👤 Patient Registration")
patient_name = st.sidebar.text_input("Name")
age = st.sidebar.number_input("Age", 1, 120, 30)
gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])

if st.sidebar.button("Register Patient"):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT OR IGNORE INTO patients (patient_id, name, age, gender)
        VALUES (?, ?, ?, ?)
    """, (patient_id, patient_name, age, gender))

    conn.commit()
    conn.close()

    st.sidebar.success("Patient Registered Successfully")

if "last_detection" not in st.session_state:
    st.session_state.last_detection = None

if "last_capture_time" not in st.session_state:
    st.session_state.last_capture_time = 0

run = st.checkbox("▶ Start Camera")

frame_placeholder = st.empty()
metrics_placeholder = st.empty()

# =========================
# PDF FUNCTION
# =========================
def generate_pdf(patient_id, disease, confidence, organ, image_path):

    timestamp = time.strftime('%Y%m%d_%H%M%S')
    readable_time = time.strftime('%Y-%m-%d %H:%M:%S')

    qr_data = f"""
Capsule AI Medical Report
Patient ID: {patient_id}
Disease: {disease}
Confidence: {confidence:.2f}%
Organ: {organ}
Generated On: {readable_time}
"""

    qr = qrcode.make(qr_data)
    qr_path = f"{SAVE_FOLDER}/{patient_id}_{timestamp}_qr.png"
    qr.save(qr_path)

    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Arial", size=14)
    pdf.cell(200, 10, txt="Capsule AI Medical Report", ln=True, align="C")
    pdf.ln(10)

    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Patient ID: {patient_id}", ln=True)
    pdf.cell(200, 10, txt=f"Disease: {disease}", ln=True)
    pdf.cell(200, 10, txt=f"Confidence: {confidence:.2f}%", ln=True)
    pdf.cell(200, 10, txt=f"Organ: {organ}", ln=True)
    pdf.cell(200, 10, txt=f"Generated On: {readable_time}", ln=True)

    pdf.ln(10)
    pdf.image(image_path, x=30, w=150)

    pdf.ln(10)
    pdf.cell(200, 10, txt="Scan QR to Verify Report", ln=True)
    pdf.image(qr_path, x=80, w=50)

    report_path = f"{SAVE_FOLDER}/{patient_id}_{timestamp}_report.pdf"
    pdf.output(report_path)

    return report_path

# =========================
# MAIN LOOP
# =========================
if run:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Camera not accessible")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        input_tensor = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        confidence, predicted_idx = torch.max(probabilities, 0)
        confidence = confidence.item() * 100

        disease_name = classes[predicted_idx.item()]
        organ_name = organ_map.get(disease_name, "GI Tract")

        if confidence < confidence_threshold:
            status = "UNCERTAIN"
            color = "orange"

        elif disease_name.lower() == "normal":
            status = "NORMAL"
            color = "green"

        else:
            status = "DISEASE DETECTED"
            color = "red"

            if time.time() - st.session_state.last_capture_time > 5:
                timestamp_img = time.strftime("%Y%m%d_%H%M%S")
                image_path = f"{SAVE_FOLDER}/{patient_id}_{timestamp_img}.jpg"
                cv2.imwrite(image_path, frame)

                # Convert image to binary
                _, buffer = cv2.imencode('.jpg', frame)
                image_binary = buffer.tobytes()

                # Store in DB
                conn = sqlite3.connect(DB_NAME)
                cursor = conn.cursor()

                cursor.execute("""
                    INSERT INTO detections
                    (patient_id, disease, confidence, organ, timestamp, image_path, image_blob)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    patient_id,
                    disease_name,
                    confidence,
                    organ_name,
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    image_path,
                    image_binary
                ))

                conn.commit()
                conn.close()

                st.session_state.last_detection = {
                    "patient_id": patient_id,
                    "disease": disease_name,
                    "confidence": confidence,
                    "organ": organ_name,
                    "image_path": image_path
                }

                st.session_state.last_capture_time = time.time()

        with metrics_placeholder.container():
            col1, col2, col3, col4 = st.columns(4)
            col1.markdown(f"### Status: :{color}[{status}]")
            col2.metric("Disease", disease_name)
            col3.metric("Confidence", f"{confidence:.2f}%")
            col4.metric("Organ", organ_name)

        frame_placeholder.image(rgb)
        time.sleep(0.03)

    cap.release()

# =========================
# REPORT DOWNLOAD
# =========================
if st.session_state.last_detection:

    st.subheader("📄 Generate Medical Report")

    if st.button("Generate PDF Report"):
        data = st.session_state.last_detection

        report_path = generate_pdf(
            data["patient_id"],
            data["disease"],
            data["confidence"],
            data["organ"],
            data["image_path"]
        )

        with open(report_path, "rb") as f:
            st.download_button(
                label="⬇ Download Report",
                data=f,
                file_name=os.path.basename(report_path),
                mime="application/pdf"
            )