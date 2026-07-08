import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet_v2 import preprocess_input

# ======================
# AYARLAR
# ======================
IMG_SIZE = 256
MODEL_PATH = "model.h5"
IMG_PATH = r"head_ct\1_0_100.jpg"
LAST_CONV_LAYER = "conv5_block3_out"

# ======================
# MODELİ YÜKLE
# ======================
model = load_model(
    MODEL_PATH,
    custom_objects={"preprocess_input": preprocess_input}
)

print("Model yüklendi")

# ======================
# RESNET ALT MODELİ
# ======================
resnet = model.get_layer("resnet50v2")

# ======================
# GÖRÜNTÜYÜ YÜKLE
# ======================
img = cv2.imread(IMG_PATH)
if img is None:
    raise FileNotFoundError(f"Görüntü bulunamadı: {IMG_PATH}")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img.astype("float32")

input_tensor = np.expand_dims(img, axis=0)

# ======================
# MODELİ ÇAĞIR (GRAPH OLUŞSUN)
# ======================
_ = model(input_tensor)

# ======================
# GRAD-CAM MODELİ
# ======================
grad_model = tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[
        resnet.get_layer(LAST_CONV_LAYER).output,
        model.outputs[0]   # 🔴 KRİTİK SATIR
    ]
)

# ======================
# GRAD-CAM HESABI
# ======================
with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(input_tensor)
    loss = predictions[:, 0]

grads = tape.gradient(loss, conv_outputs)
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

conv_outputs = conv_outputs[0]
heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)

heatmap = tf.maximum(heatmap, 0)
heatmap /= tf.reduce_max(heatmap)
heatmap = heatmap.numpy()

# ======================
# ISI HARİTASI
# ======================
heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(
    cv2.cvtColor(img.astype("uint8"), cv2.COLOR_RGB2BGR),
    0.6,
    heatmap,
    0.4,
    0
)

# ======================
# GÖRSELLEŞTİR
# ======================
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Original CT")
plt.imshow(img.astype("uint8"))
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Grad-CAM")
plt.imshow(heatmap)
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Overlay")
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.tight_layout()
plt.show()
