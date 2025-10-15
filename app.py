import streamlit as st
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
from PIL import Image
import torch

# Title and layout
st.set_page_config(page_title="Image Description Generator", layout="centered")

st.markdown(
    "<h1 style='text-align: center; color: #007bff;'>🖼️ Image Description Generator</h1>",
    unsafe_allow_html=True
)

# Load model and tokenizer once using cache
@st.cache_resource
def load_model():
    model_name = "nlpconnect/vit-gpt2-image-captioning"
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    feature_extractor = ViTImageProcessor.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, feature_extractor, tokenizer, device

model, feature_extractor, tokenizer, device = load_model()

# Function to generate description
def generate_caption(image):
    if image.mode != "RGB":
        image = image.convert(mode="RGB")

    pixel_values = feature_extractor(images=[image], return_tensors="pt").pixel_values.to(device)
    output_ids = model.generate(pixel_values, max_length=16, num_beams=4)
    caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return caption.capitalize()

# Upload section
uploaded_file = st.file_uploader("Upload an image to generate description", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Generate Description"):
        with st.spinner("Generating description..."):
            caption = generate_caption(image)
        st.success("✅ Description Generated!")
        st.write(f"**{caption}**")

        st.download_button(
            label="📋 Copy Description",
            data=caption,
            file_name="description.txt",
            mime="text/plain",
            use_container_width=True,
            type="primary"
        )
