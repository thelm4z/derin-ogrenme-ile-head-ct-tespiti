import streamlit as st
import numpy as np
import cv2
from PIL import Image

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet_v2 import preprocess_input

IMG_SIZE = 256

@st.cache_resource
def load_trained_model(model_path: str):
    # H5 kullanıyorsan Lambda için gerekebilir
    return load_model(model_path, custom_objects={"preprocess_input": preprocess_input})

def preprocess_image(uploaded_file):
    """
    Yüklenen görseli:
    - RGB'ye çevirir (garanti 3 kanal)
    - 256x256 resize
    - float32 0-255 aralığında döndürür
    """
    try:
        image = Image.open(uploaded_file).convert("RGB")
        img_arr = np.array(image)  # RGB, uint8

        resized = cv2.resize(img_arr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        x = resized.astype(np.float32)  # 0-255 float32
        x = np.expand_dims(x, axis=0)   # (1, 256, 256, 3)
        return x

    except Exception as e:
        st.error(f"Görüntü işlenirken hata oluştu: {e}")
        return None

st.title("Acil Patoloji Triyaj Sistemi - Kafa BT (ResNet50V2)")

MODEL_FILENAME = "model.h5"  # öneri: model.keras
try:
    model = load_trained_model(MODEL_FILENAME)
except (IOError, FileNotFoundError):
    st.error(f"HATA: '{MODEL_FILENAME}' modeli bulunamadı!")
    st.info("Önce modeli eğitip kaydettiğinden emin ol.")
    st.stop()
except Exception as e:
    st.error(f"Model yüklenirken hata: {e}")
    st.stop()

uploaded_file = st.file_uploader("Lütfen bir görüntü (PNG, JPG, JPEG) yükleyin...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Yüklenen Görüntü", use_container_width=True)

    x = preprocess_image(uploaded_file)
    if x is not None:
        try:
            confidence = float(model.predict(x, verbose=0)[0][0])
            risk_score = confidence * 100

            st.subheader(f"Modelin Risk Skoru: {risk_score:.2f} / 100")

            if confidence >= 0.5:
                st.error("SONUÇ: Kanama Riski Tespit Edildi (Durum: 1)")
                st.warning("Bu görüntü YÜKSEK RİSK olarak değerlendirilmiştir.")
            else:
                st.success("SONUÇ: Kanama Riski Tespit Edilmedi (Durum: 0)")
                st.info("Bu görüntü DÜŞÜK RİSK olarak değerlendirilmiştir.")

        except Exception as e:
            st.error(f"Tahmin yapılırken bir hata oluştu: {e}")
