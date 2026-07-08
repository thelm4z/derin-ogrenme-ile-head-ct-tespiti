import os
import sys
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications.resnet_v2 import ResNet50V2, preprocess_input


# ----------------------------
# 1) Ayarlar
# ----------------------------
IMAGE_DIR = "head_ct"
LABEL_FILE = "labels.csv"

IMG_SIZE = 256
BATCH_SIZE = 16  # (Not: şu an numpy ile fit ediyorsun, istersen dataset'e geçiririz)
LEARNING_RATE = 1e-4
EPOCHS = 50

SUPPORTED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]

# İstersen sabit ağırlık
USE_MANUAL_CLASS_WEIGHT = True
POSITIVE_CLASS_WEIGHT = 10.0  # 1 sınıfını daha önemli yap

# Kaydetme
MODEL_FILENAME = "model.keras"  # istersen "model.h5"


# ----------------------------
# 2) Güvenli görüntü okuma
# ----------------------------
def read_image_as_rgb(path: str, target_size: int) -> np.ndarray | None:
    """
    Görseli güvenli şekilde okur:
    - Gray -> RGB
    - BGRA -> RGB (alpha atılır)
    - BGR -> RGB
    Çıktı: float32, 0-255 aralığında (preprocess_input sonra)
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None

    # Kanal dönüştürme
    if img.ndim == 2:
        # Gray
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        # BGRA
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        # BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize
    img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32)  # 0-255 float32


# ----------------------------
# 3) Veri yükleme
# ----------------------------
print("Veri yükleniyor...")

try:
    df = pd.read_csv(LABEL_FILE, dtype={"id": str})
    df.columns = df.columns.str.strip()
except FileNotFoundError:
    print(f"HATA: '{LABEL_FILE}' dosyası bulunamadı.")
    sys.exit()
except Exception as e:
    print(f"Uyarı: CSV okuma sırasında sorun oldu ({e}). Yeniden deniyorum...")
    df = pd.read_csv(LABEL_FILE)
    df.columns = df.columns.str.strip()

if not os.path.isdir(IMAGE_DIR):
    print(f"HATA: '{IMAGE_DIR}' klasörü bulunamadı.")
    sys.exit()

images, labels = [], []
print(f"'{IMAGE_DIR}' klasöründen görüntüler işleniyor...")

for _, row in df.iterrows():
    if pd.isna(row.get("hemorrhage")) or pd.isna(row.get("id")):
        continue

    img_id = str(row["id"]).strip().replace(".0", "")

    try:
        label = int(float(row["hemorrhage"]))
    except ValueError:
        continue

    # Dosyayı bul
    img_path = None
    for ext in SUPPORTED_EXTENSIONS:
        p = os.path.join(IMAGE_DIR, img_id + ext)
        if os.path.exists(p):
            img_path = p
            break

    if img_path is None:
        continue

    img_arr = read_image_as_rgb(img_path, IMG_SIZE)
    if img_arr is None:
        print(f"Uyarı: {img_path} okunamadı (imread None).")
        continue

    images.append(img_arr)
    labels.append(label)

if not images:
    print("HATA: Hiç görüntü yüklenemedi.")
    sys.exit()

X = np.asarray(images, dtype=np.float32)  # (N, H, W, 3), 0-255
y = np.asarray(labels, dtype=np.int32)

print(f"Toplam {len(X)} adet görüntü yüklendi.")
print("Etiket dağılımı:")
print(pd.Series(y).value_counts())


# ----------------------------
# 4) Train/Val split
# ----------------------------
try:
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError:
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

print(f"Eğitim seti: {len(X_train)}, Doğrulama seti: {len(X_val)}")


# ----------------------------
# 5) Class weight
# ----------------------------
if USE_MANUAL_CLASS_WEIGHT:
    class_weights_dict = {0: 1.0, 1: float(POSITIVE_CLASS_WEIGHT)}
else:
    weights = class_weight.compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weights_dict = {int(c): float(w) for c, w in zip(np.unique(y_train), weights)}

print(f"Sınıf Ağırlıkları: {class_weights_dict}")


# ----------------------------
# 6) Model (Functional API)
# ----------------------------
print("ResNet50V2 modeli oluşturuluyor...")

data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ],
    name="data_augmentation",
)

base_model = ResNet50V2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)

# önce dondur
base_model.trainable = False

# Son katmanları aç (fine-tune)
fine_tune_at = -30
for layer in base_model.layers[fine_tune_at:]:
    # BatchNorm katmanlarını sabit tutmak daha stabil
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
    else:
        layer.trainable = True

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")

x = data_augmentation(inputs)               # 0-255
x = tf.keras.layers.Lambda(preprocess_input, name="preprocess")(x)  # ResNetV2 preprocess
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.5)(x)
outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="pred")(x)

model = tf.keras.Model(inputs, outputs, name="ct_resnet50v2")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ],
)

model.summary()


# ----------------------------
# 7) Eğitim
# ----------------------------
early_stopping = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)

print(f"Model eğitimi başlıyor (En fazla {EPOCHS} epoch)...")
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    callbacks=[early_stopping, reduce_lr],
    class_weight=class_weights_dict,
    batch_size=BATCH_SIZE,
    shuffle=True,
)


# ----------------------------
# 8) Kaydet
# ----------------------------
print(f"Model eğitimi tamamlandı. '{MODEL_FILENAME}' olarak kaydediliyor...")
model.save(MODEL_FILENAME)
print(f"İşlem tamamlandı. '{MODEL_FILENAME}' dosyası oluşturuldu.")
