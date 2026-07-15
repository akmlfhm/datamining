import io
import os
import base64

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import matplotlib.cm as cm

import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "efficientnetb0_dr.h5")
CLASS_INDICES_PATH = os.path.join(os.path.dirname(__file__), "model", "class_indices.txt")
IMG_SIZE = 224

# Urutan default (fallback) kalau class_indices.txt tidak ditemukan.
# PENTING: urutan ini HARUS sama persis dengan urutan folder kelas saat training
# (flow_from_directory mengurutkan nama folder secara alfabetis).
DEFAULT_CLASSES = ["Mild", "Moderate", "No_DR", "Proliferate_DR", "Severe"]


def load_classes():
    """Baca urutan kelas dari class_indices.txt yang otomatis dibuat notebook
    training (Langkah 5), supaya urutan label di backend selalu sinkron dengan
    urutan yang dipelajari model — tidak perlu diketik ulang manual dan rawan salah."""
    if os.path.exists(CLASS_INDICES_PATH):
        idx_to_name = {}
        with open(CLASS_INDICES_PATH) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                idx_str, name = line.split(":", 1)
                idx_to_name[int(idx_str.strip())] = name.strip()
        classes = [idx_to_name[i] for i in range(len(idx_to_name))]
        print(f"[app] Urutan kelas dibaca dari {CLASS_INDICES_PATH}: {classes}")
        return classes
    print("[app] PERINGATAN: class_indices.txt tidak ditemukan, memakai urutan default.")
    print(f"[app] Cek ulang urutan ini sesuai hasil training kamu: {DEFAULT_CLASSES}")
    return DEFAULT_CLASSES


CLASSES = load_classes()

app = Flask(__name__)
CORS(app)  # izinkan index.html (file:// atau server lain) memanggil API ini


# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
def build_untrained_model():
    """Bangun arsitektur EfficientNetB0 + head klasifikasi 5 kelas.
    Dipakai sebagai fallback kalau file model terlatih belum ada,
    supaya backend tetap bisa dites end-to-end sebelum training selesai.
    """
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    return tf.keras.Model(base.input, out)


if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    MODEL_IS_TRAINED = True
    print(f"[app] Model terlatih dimuat dari {MODEL_PATH}")
else:
    model = build_untrained_model()
    MODEL_IS_TRAINED = False
    print("[app] PERINGATAN: model terlatih tidak ditemukan.")
    print(f"[app] Letakkan file model hasil training di: {MODEL_PATH}")
    print("[app] Sementara memakai EfficientNetB0 + bobot ImageNet + head belum dilatih.")
    print("[app] Prediksi TIDAK akan akurat sampai model terlatih diletakkan di path di atas.")


def get_layer_output_shape(layer):
    """Ambil output shape sebuah layer, kompatibel dengan Keras 2 maupun Keras 3
    (di Keras 3, atribut `output_shape` sudah dihapus dari beberapa jenis layer,
    diganti lewat `layer.output.shape`)."""
    try:
        return layer.output_shape
    except AttributeError:
        try:
            return layer.output.shape
        except Exception:
            return None


def find_last_conv_layer(m):
    """Cari layer konvolusi terakhir (output 4D: batch, height, width, channel)
    secara otomatis untuk Grad-CAM."""
    for layer in reversed(m.layers):
        shape = get_layer_output_shape(layer)
        if shape is not None and len(shape) == 4:
            return layer.name
    raise ValueError("Tidak ditemukan layer konvolusi pada model ini.")


LAST_CONV_LAYER = find_last_conv_layer(model)
print(f"[app] Layer konvolusi terakhir untuk Grad-CAM: {LAST_CONV_LAYER}")


# ---------------------------------------------------------------------------
# Preprocessing & Grad-CAM
# ---------------------------------------------------------------------------
def preprocess_image(pil_img: Image.Image):
    resized = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(resized).astype("float32")
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0), resized


def make_gradcam_heatmap(img_array, pred_index):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(LAST_CONV_LAYER).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, pred_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(pil_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45):
    heatmap_resized = Image.fromarray(np.uint8(255 * heatmap)).resize(pil_img.size)
    heatmap_arr = np.array(heatmap_resized) / 255.0

    colormap = cm.get_cmap("jet")
    colored = colormap(heatmap_arr)[:, :, :3]
    colored_img = Image.fromarray(np.uint8(colored * 255)).convert("RGB")

    base_img = pil_img.convert("RGB")
    return Image.blend(base_img, colored_img, alpha)


def pil_to_base64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_trained": MODEL_IS_TRAINED,
        "last_conv_layer": LAST_CONV_LAYER,
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "Tidak ada file terkirim, gunakan field 'file'"}), 400

    file = request.files["file"]
    try:
        pil_img = Image.open(file.stream)
    except Exception:
        return jsonify({"error": "File yang dikirim bukan gambar yang valid"}), 400

    img_array, resized_img = preprocess_image(pil_img)

    preds = model.predict(img_array, verbose=0)[0]
    pred_index = int(np.argmax(preds))

    heatmap = make_gradcam_heatmap(img_array, pred_index)
    overlay = overlay_heatmap(resized_img, heatmap)

    return jsonify({
        "label": CLASSES[pred_index],
        "confidence": float(preds[pred_index]),
        "probs": [float(p) for p in preds],
        "classes": CLASSES,
        "heatmap": pil_to_base64(overlay),
        "model_trained": MODEL_IS_TRAINED,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)