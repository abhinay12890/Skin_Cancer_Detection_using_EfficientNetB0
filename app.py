import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import requests
from PIL import Image
from io import BytesIO
from keras.applications.efficientnet import preprocess_input
# Prevent model reload on every interaction
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model("skin_cancer_detector.keras", compile=False)

model = load_my_model()

# ---------------- GRADCAM ---------------- #

BACKBONE = "efficientnetb0"
THRESHOLD = 0.3738047480583191  # Validation-only F1-optimal threshold

base_model = model.get_layer(BACKBONE)
base_index = model.layers.index(base_model)
head_layers = model.layers[base_index + 1:]

# Rebuild the small classifier head with the SAME trained layers.
# Output: (7, 7, 1280) -> GlobalAveragePooling2D -> BatchNorm
#         -> Dense(256) -> Dropout -> Dense(1, sigmoid)
head_input = tf.keras.Input(shape=tuple(base_model.output.shape[1:]))
x = head_input
for layer in head_layers:
    x = layer(x)

gradcam_head = tf.keras.Model(head_input, x)

def get_gradcam_heatmap(img_tensor):
    """Grad-CAM from the final sigmoid output.

    img_tensor: (1, 224, 224, 3), raw pixel values in [0, 255].
    Returns a (7, 7) heatmap.
    """
    img_tensor = tf.cast(img_tensor, tf.float32)
    inputs = preprocess_input(img_tensor)

    with tf.GradientTape() as tape:
        # Final feature map of the last convolutional block: (1, 7, 7, 1280)
        conv_outputs = base_model(inputs, training=False)
        tape.watch(conv_outputs)

        # Same trained head, so this is the actual final probability: (1, 1)
        predictions = gradcam_head(conv_outputs, training=False)
        loss = predictions[0, 0]          # scalar

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise RuntimeError("No gradients for the final output")

    # Channel importance: average gradients over height and width
    pooled_grads = tf.cast(tf.reduce_mean(grads, axis=(0, 1, 2)), tf.float32)
    conv_outputs = tf.cast(conv_outputs[0], tf.float32)

    # Weighted combination of feature maps, ReLU, normalize
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    heatmap = heatmap / tf.maximum(tf.reduce_max(heatmap), 1e-8)

    heatmap = heatmap.numpy()
    assert heatmap.shape == (7, 7), heatmap.shape
    return heatmap

# ---------------- Overlay ---------------- #

def overlay_heatmap(image, heatmap, alpha=0.4):
    heatmap_uint8 = np.uint8(255 * heatmap)
    
    jet_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    jet_heatmap = cv2.cvtColor(jet_heatmap, cv2.COLOR_BGR2RGB)
    jet_heatmap = cv2.resize(jet_heatmap, (image.shape[1], image.shape[0]))

    # Superimpose the heatmap onto original image
    superimposed_img = image * (1 - alpha) + jet_heatmap * alpha
    return np.uint8(np.clip(superimposed_img, 0, 255))

# ---------------- UI ---------------- #

st.title("AI-Powered Skin Cancer Detection with Explainable Grad-CAM")

st.markdown(
    """
    Upload a dermoscopic image to receive an AI-assisted prediction.
    
    ⚠️ **Disclaimer:** This tool is for educational purposes only and is not a medical diagnosis.
    """
)

uploaded_file = st.file_uploader("Upload a dermoscopic image", type=["jpg", "png", "jpeg"])
image_url = st.text_input("OR paste an image URL")

image = None

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

elif image_url:
    try:
        response = requests.get(image_url, timeout=5)
        img = Image.open(BytesIO(response.content)).convert("RGB")
        image = np.array(img)
    except Exception:
        st.error("Could not load image from URL.")

# Only run analysis if an image exists
if image is not None:
    # -------- Preprocess -------- #
    resized = cv2.resize(image, (224, 224))
    img_tensor = np.expand_dims(resized, axis=0)
    img_tensor = tf.cast(img_tensor, tf.float32)

    with st.spinner("Analyzing lesion..."):
        # Preprocess for EfficientNet specifically
        processed_input = tf.keras.applications.efficientnet.preprocess_input(img_tensor)
        pred = model.predict(processed_input, verbose=0)[0][0]
        
        heatmap = get_gradcam_heatmap(img_tensor)
        overlay = overlay_heatmap(image, heatmap)

        # -------- Results -------- #
        st.divider()
        st.subheader("AI Analysis Result")

        label = "Cancer" if pred >= THRESHOLD else "Normal"

        if label == "Cancer":
            st.error(f"Prediction: {label}")
        else:
            st.success(f"Prediction: {label}")

        confidence = float(pred) if pred >= THRESHOLD else 1 - float(pred)
        st.progress(confidence)
        st.caption(f"Raw Model Output Score: **{pred:.3f}**")

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original Image", width="stretch")
        with col2:
            st.image(overlay, caption="Grad-CAM (Heatmap)", width="stretch")
