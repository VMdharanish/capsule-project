import streamlit as st
import os
from PIL import Image
import pandas as pd

st.set_page_config(layout="wide")
st.title("👤 Patient Profile")

BASE_FOLDER = "patients"

if not os.path.exists(BASE_FOLDER):
    st.warning("No patients available.")
    st.stop()

# List available patients
patients = os.listdir(BASE_FOLDER)

if not patients:
    st.warning("No patient records found.")
    st.stop()

selected_patient = st.selectbox("Select Patient ID", patients)

patient_folder = f"{BASE_FOLDER}/{selected_patient}"
image_folder = f"{patient_folder}/images"
report_folder = f"{patient_folder}/reports"

st.header(f"Patient: {selected_patient}")

# ======================
# SHOW IMAGES
# ======================
st.subheader("📸 Captured Images")

if os.path.exists(image_folder):
    images = os.listdir(image_folder)
    if images:
        cols = st.columns(4)
        for i, img in enumerate(images):
            img_path = f"{image_folder}/{img}"
            image = Image.open(img_path)
            cols[i % 4].image(image, caption=img, use_column_width=True)
    else:
        st.info("No images found.")
else:
    st.info("No image folder found.")

# ======================
# SHOW REPORTS
# ======================
st.subheader("📄 Reports")

if os.path.exists(report_folder):
    reports = os.listdir(report_folder)
    if reports:
        for report in reports:
            report_path = f"{report_folder}/{report}"
            with open(report_path, "rb") as f:
                st.download_button(
                    label=f"Download {report}",
                    data=f,
                    file_name=report,
                    mime="application/pdf"
                )
    else:
        st.info("No reports found.")
else:
    st.info("No report folder found.")