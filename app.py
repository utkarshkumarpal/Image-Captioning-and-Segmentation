import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import requests
from io import BytesIO
from model import CNN_Encoder, TransformerEncoderLayer, TransformerDecoderLayer, ImageCaptioningModel, tokenizer, idx2word, MAX_LENGTH

# ---------------- Paths ----------------
CAPTION_WEIGHTS_PATH = "saved_models/model.weights.h5"
SEG_MODEL_PATH = "saved_models/segmentation_model.h5"

if not os.path.exists(CAPTION_WEIGHTS_PATH):
    raise FileNotFoundError(f"Caption model weights not found at {CAPTION_WEIGHTS_PATH}")
if not os.path.exists(SEG_MODEL_PATH):
    raise FileNotFoundError(f"Segmentation model not found at {SEG_MODEL_PATH}")

# ---------------- Build Caption Model ----------------
encoder = TransformerEncoderLayer(embed_dim=512, num_heads=1)
decoder = TransformerDecoderLayer(embed_dim=512, units=512, num_heads=8)
cnn_model = CNN_Encoder()
caption_model = ImageCaptioningModel(cnn_model=cnn_model, encoder=encoder, decoder=decoder)

# Build the model by calling it once on dummy data
dummy_img = tf.random.normal([1, 299, 299, 3])
dummy_caption = tf.zeros([1, MAX_LENGTH], dtype=tf.int32)
caption_model((dummy_img, dummy_caption))

# Load weights
caption_model.load_weights(CAPTION_WEIGHTS_PATH)

# ---------------- Load Segmentation Model ----------------
seg_model = tf.keras.models.load_model(SEG_MODEL_PATH)

# ---------------- Captioning ----------------
def load_image(img_path):
    img = tf.io.read_file(img_path)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (299, 299))
    img = tf.keras.applications.inception_v3.preprocess_input(img)
    return tf.expand_dims(img, axis=0)

def generate_caption(img_path, add_noise=False):
    img = load_image(img_path)

    if add_noise:
        noise = tf.random.normal(img.shape) * 0.1
        img = img + noise
        img = (img - tf.reduce_min(img)) / (tf.reduce_max(img) - tf.reduce_min(img))

    img_embed = caption_model.cnn_model(img)
    img_encoded = caption_model.encoder(img_embed, training=False)

    y_inp = "[start]"
    for i in range(MAX_LENGTH - 1):
        tokenized = tokenizer([y_inp])[:, :-1]
        mask = tf.cast(tokenized != 0, tf.int32)
        pred = caption_model.decoder(tokenized, img_encoded, training=False, mask=mask)
        pred_idx = np.argmax(pred[0, i, :])
        pred_word = idx2word(pred_idx).numpy().decode("utf-8")
        if pred_word == "[end]":
            break
        y_inp += " " + pred_word

    return y_inp.replace("[start] ", "")

# ---------------- Segmentation ----------------
def preprocess_seg_image(img_pil, target_size=(128, 128)):
    img = img_pil.resize(target_size)
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

def postprocess_mask(pred_mask):
    pred_mask = pred_mask[0]
    if pred_mask.shape[-1] > 1:
        pred_mask = np.argmax(pred_mask, axis=-1)
    else:
        pred_mask = pred_mask.squeeze()
    return pred_mask

def overlay_mask(image, mask, alpha=0.5):
    # Resize mask to original image size
    mask_resized = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize(image.size, resample=Image.NEAREST))
    
    # Create color mask
    color_mask = np.zeros_like(np.array(image))
    color_mask[:, :, 0] = mask_resized  # Red channel
    
    overlay = Image.blend(image, Image.fromarray(color_mask), alpha=alpha)
    return overlay

# ---------------- Streamlit UI ----------------
st.title("Image Captioning & Segmentation Web App")

# --- URL Input ---
img_url = st.text_input("Enter Image URL")
uploaded_file = st.file_uploader("Or upload an image...", type=["jpg", "jpeg", "png"])

image_source = None

if img_url:
    try:
        response = requests.get(img_url)
        image_source = Image.open(BytesIO(response.content)).convert("RGB")
    except:
        st.error("Could not load image from URL.")
elif uploaded_file is not None:
    image_source = Image.open(uploaded_file).convert("RGB")

if image_source is not None:
    st.image(image_source, caption="Input Image", use_container_width=True)

    # Save temp file for captioning
    temp_path = "temp_img.jpg"
    image_source.save(temp_path)

    # Generate caption
    caption = generate_caption(temp_path)
    st.subheader("Predicted Caption:")
    st.write(caption)

    # Segmentation
    img_array = preprocess_seg_image(image_source, target_size=(128, 128))
    pred_mask = seg_model.predict(img_array)
    mask = postprocess_mask(pred_mask)

    st.subheader("Predicted Segmentation Mask")
    st.image(mask, caption="Predicted Mask", use_container_width=True, clamp=True)

    overlay = overlay_mask(image_source, mask)
    st.subheader("Overlayed Mask on Image")
    st.image(overlay, caption="Overlay", use_container_width=True)

    # Cleanup
    if os.path.exists(temp_path):
        os.remove(temp_path)
