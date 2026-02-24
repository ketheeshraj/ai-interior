import streamlit as st
from PIL import Image
import os
from modules.recommender import Recommender

st.set_page_config(page_title="INTERIODES", layout="wide")

# -------- LOAD AI ENGINE --------
@st.cache_resource
def load_model():
    return Recommender()

rec = load_model()

# ---------------- HEADER ----------------
col1, col2 = st.columns([4, 2])

with col1:
    st.title("🏠 INTERIODES")
    st.caption("AI-Based Interior Design Recommendation System")

with col2:
    st.write("")
    st.write("")
    st.button("Home")
    st.button("Recommendations")
    st.button("AR View")
    st.button("Login")

st.divider()

# ---------------- UPLOAD SECTION ----------------
st.markdown("## 📸 Upload Your Room Photo")
st.caption("Get personalized design suggestions for your space.")

uploaded_file = st.file_uploader(
    "Drag & Drop or Browse File",
    type=["jpg", "jpeg", "png"]
)

# ---------------- OPTIONS ----------------
col1, col2 = st.columns(2)

with col1:
    room_type = st.selectbox(
        "Select Room Type",
        ["Living Room", "Bedroom", "Kitchen", "Office"]
    )

with col2:
    style_pref = st.selectbox(
        "Choose Style Preference",
        ["Modern", "Classic", "Minimal", "Rustic"]
    )

generate = st.button("🚀 Generate Recommendations")

st.divider()

# ---------------- IMAGE PREVIEW ----------------
img_path = None

if uploaded_file is not None:
    os.makedirs("static", exist_ok=True)
    img_path = "static/input.jpg"

    with open(img_path, "wb") as f:
        f.write(uploaded_file.read())

    image = Image.open(img_path)
    st.image(image, caption="Uploaded Room Image", use_container_width=True)

# ---------------- AI RECOMMENDATIONS ----------------
# ---------------- AI RECOMMENDATIONS ----------------
if generate and img_path:

    with st.spinner("AI is finding matching furniture..."):
        results = rec.recommend(img_path)

    st.subheader("🪑 Recommended Furniture")

    cols = st.columns(len(results))

    for col, (path, score) in zip(cols, results):

    # ✅ Get furniture category correctly
        category = os.path.basename(os.path.dirname(path))

        with col:
            st.image(path, use_container_width=True)
            st.caption(f"Similarity: {round(score,2)}")

            ar_url = f"http://localhost:8000/interior_ar.html?model={category}.glb&room=input.jpg"

            st.markdown(
                f'<a href="{ar_url}" target="_blank">'
                f'<button>View in AR</button></a>',
                unsafe_allow_html=True
            )
    st.divider()

    # ---------------- DESIGN SUMMARY ----------------
    st.subheader("📊 Design Summary")

    col1, col2, col3 = st.columns([2, 2, 1])

    with col1:
        st.write("**Style:**", style_pref)

    with col2:
        st.write("**Color Palette:**")
        st.color_picker("Primary Color", "#C2A878")

    with col3:
        st.write("")
        st.write("")
        st.button("💾 Save Design")
        st.button("📤 Share")