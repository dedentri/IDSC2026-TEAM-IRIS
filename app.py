import streamlit as st
from PIL import Image
import requests
from io import BytesIO
import numpy as np
import tensorflow as tf

from streamlit_echarts import st_echarts
from tensorflow.keras.applications.efficientnet import preprocess_input

IMG_SIZE = 380

def focal_loss(gamma=2., alpha=.25):
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
        pt = tf.exp(-bce)
        focal = alpha * (1 - pt) ** gamma * bce
        return tf.reduce_mean(focal)
    return loss

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "/content/glaucoma_hybrid_model.keras",
        custom_objects={"loss": focal_loss()}
    )

model = load_model()

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))

    img_array = np.array(image).astype(np.float32)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

st.set_page_config(layout="wide")
def circular_chart(label, value, color):
    option = {
        "series": [
            {
                "type": "gauge",
                "startAngle": 90,
                "endAngle": -270,
                "progress": {"show": True, "width": 10, "itemStyle": {"color": color}},
                "axisLine": {"lineStyle": {"width": 10}},
                "axisTick": {"show": False},
                "splitLine": {"show": False},
                "axisLabel": {"show": False},
                "pointer": {"show": False},
                "detail": {
                    "valueAnimation": True,
                    "formatter": f"{value}%",
                    "fontSize": 18,
                },
                "data": [{"value": value}],
            }
        ]
    }
    st_echarts(option, height="180px")
    st.markdown(f"<div style='text-align:center'>{label}</div>", unsafe_allow_html=True)

# CSS
st.markdown("""
<style>

/* Background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #eef2f7, #f8fbff);
}

/* Center text */
.center {
    text-align: center;
}

/* Title */
.title {
    font-size: 36px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    color: #6b7280;
    font-size: 16px;
}

/* Card */
.card {
    background: rgba(255,255,255,0.85);
    backdrop-filter: blur(10px);
    padding: 25px;
    border-radius: 20px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.08);
    transition: 0.3s;
}

.card:hover {
    transform: translateY(-3px);
}

/* Upload box */
.upload-box {
    border: 2px dashed #cbd5e1;
    padding: 50px;
    border-radius: 16px;
    text-align: center;
    color: #64748b;
    transition: 0.3s;
}

.upload-box:hover {
    border-color: #1da1a2;
    background: #f0fdfd;
}

/* Button */
.stButton>button {
    width: 100%;
    height: 55px;
    border-radius: 14px;
    font-size: 16px;
    font-weight: 600;
    color: white;
    background: linear-gradient(90deg, #36d1dc, #5b86e5);
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.02);
    box-shadow: 0 6px 20px rgba(0,0,0,0.15);
}

/* Result box */
.result-box {
    display: flex;
    justify-content: center;
    align-items: center;
    height: 360px;
    border-radius: 20px;
    background: #f8fafc;
    text-align: center;
    color: #6b7280;
}

/* Badge */
.badge {
    padding: 6px 12px;
    border-radius: 10px;
    font-weight: 600;
    color: white;
}

.red { background: #ef4444; }
.green { background: #22c55e; }

/* Footer */
.footer {
    text-align: center;
    color: #6b7280;
    font-size: 13px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.06);
    margin-bottom: 15px;
    text-align: center;
}

.metric-card:hover {
    transform: translateY(-3px);
}

/* kasih jarak antar kolom */
.block-container .element-container {
    padding-top: 5px;
}

/* spacing grid */
.metric-row {
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)



st.markdown("""
<div class="center">
    <div class="title">Deteksi <span style='color:#1da1a2'>Glaukoma</span> Berbasis AI</div>
    <div class="subtitle">Upload gambar fundus mata dan biarkan AI menganalisis risiko secara instan</div>
</div>
""", unsafe_allow_html=True)

st.write("")


left, right = st.columns([1,1])
image = None

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📥 Input Gambar")

    tab1, tab2 = st.tabs(["Upload", "URL"])

    with tab1:
        file = st.file_uploader("Upload", label_visibility="collapsed")
        if file:
            image = Image.open(file)

    with tab2:
        url = st.text_input("Masukkan URL gambar")
        if url:
            try:
                response = requests.get(url)
                image = Image.open(BytesIO(response.content))
            except:
                st.error("Gagal load gambar")

    if image:
        st.image(image, use_container_width=True)
    else:
        st.markdown("""
        <div class="upload-box">
            📤 <br><br>
            Drag & drop gambar di sini <br>
            <small>atau klik untuk upload</small>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    analyze = st.button("🔍 Analyze Image")

    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    if analyze and image:
        with st.spinner("🔍 Menganalisis gambar..."):
            x = preprocess_image(image)

            glaucoma_pred, quality_pred = model.predict(x)

            glaucoma = float(glaucoma_pred[0][0])
            quality = float(quality_pred[0][0])

            non_glaucoma = 1 - glaucoma
            confidence = max(glaucoma, non_glaucoma)

            result = "Glaucoma" if glaucoma > 0.5 else "Non-Glaucoma"

            if quality < 3:
                st.warning("⚠️ Kualitas gambar rendah, hasil mungkin kurang akurat")

            if result == "Glaucoma":
                st.markdown(f"""
                <div class="metric-card" style="text-align:center">
                    <div class="metric-title">Prediction Result</div>
                    <div class="badge red">⚠️ {result}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="metric-card" style="text-align:center">
                    <div class="metric-title">Prediction Result</div>
                    <div class="badge green">✅ {result}</div>
                </div>
                """, unsafe_allow_html=True)

            st.write("")

            # ROW 1
            col1, col2 = st.columns(2)

            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.markdown('<div class="metric-title">Glaucoma Probability</div>', unsafe_allow_html=True)
                circular_chart("", round(glaucoma * 100, 1), "#ef4444")
                st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.markdown('<div class="metric-title">Non-Glaucoma Probability</div>', unsafe_allow_html=True)
                circular_chart("", round(non_glaucoma * 100, 1), "#22c55e")
                st.markdown('</div>', unsafe_allow_html=True)

            st.write("")

            # ROW 2
            col3, col4 = st.columns(2)

            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.markdown(f'<div class="metric-title">Image Quality: {quality:.2f} / 10</div>', unsafe_allow_html=True)
                circular_chart("", round(quality * 10, 1), "#a855f7")
                st.markdown('</div>', unsafe_allow_html=True)

            with col4:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.markdown('<div class="metric-title">Confidence</div>', unsafe_allow_html=True)
                circular_chart("", round(confidence * 100, 1), "#3b82f6")
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.write("")
        st.write("")
        st.write("")
        st.markdown("""
        <div class="result-box">
            <div>
                <br><br>
                <b>Siap Menganalisis</b><br>
                Upload gambar untuk memulai
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# FOOTER
st.markdown("---")

st.markdown("""
<div class="footer">
GlaucoScan © 2026 — Hasil bersifat simulasi dan bukan diagnosis medis.
</div>
""", unsafe_allow_html=True)