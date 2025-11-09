import streamlit as st
from roboflow import Roboflow
import cv2
import numpy as np
import easyocr
from PIL import Image
import io

# --- Configuration ---
st.set_page_config(page_title="Book Spine OCR", layout="wide")

# Initialize the OCR reader
# This will download the model the first time it's run
reader = easyocr.Reader(['en'], gpu=False) # Specify English, disable GPU for broader compatibility

# --- Roboflow Model Loading ---
# NOTE: Caching the model to prevent reloading on every run
@st.cache_resource
def load_roboflow_model():
    """
    Loads the Roboflow model and returns the model object.
    Caches the result to avoid re-authenticating and loading on every interaction.
    """
    # Load your credentials from Streamlit secrets
    # It's better to use secrets than to hardcode keys
    try:
        rf = Roboflow(api_key=st.secrets["FfBEBwQuPOekfMmU599Q"])
        project = rf.workspace().project("libvision") # REPLACE with your model ID
        model = project.version("2").model # REPLACE with your version number
        return model
    except Exception as e:
        st.error(f"Failed to load model from Roboflow. Check your credentials and model details. Error: {e}")
        return None

# --- Main Application Logic ---
def get_spines_and_text(uploaded_file, model):
    """
    Takes an uploaded image file, detects book spines, performs OCR,
    and returns the processed image and extracted texts.
    """
    if uploaded_file is None or model is None:
        return None, []

    # Read the image from the uploaded file
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convert for display

    # Perform inference
    results = model.predict(img, confidence=40, overlap=30).json()
    
    detected_texts = []
    # Process each detected spine
    for prediction in results['predictions']:
        # Get bounding box coordinates
        x1 = int(prediction['x'] - prediction['width'] / 2)
        y1 = int(prediction['y'] - prediction['height'] / 2)
        x2 = int(prediction['x'] + prediction['width'] / 2)
        y2 = int(prediction['y'] + prediction['height'] / 2)

        # Draw the bounding box on the image
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Crop the spine from the original image
        spine_img = img[y1:y2, x1:x2]

        # --- OCR on the Cropped Spine ---
        # Rotate image if width is less than height for better vertical text detection
        (h, w) = spine_img.shape[:2]
        if h > w:
            spine_img = cv2.rotate(spine_img, cv2.ROTATE_90_CLOCKWISE)

        # Perform OCR
        ocr_result = reader.readtext(spine_img, detail=0, paragraph=True)
        
        if ocr_result:
            # Join detected text parts into a single string
            full_text = ' '.join(ocr_result)
            detected_texts.append(full_text)
            
            # Put the detected text on the main image for visualization
            (text_width, text_height), _ = cv2.getTextSize(full_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(img_rgb, (x1, y1 - text_height - 5), (x1 + text_width, y1), (0,255,0), -1)
            cv2.putText(img_rgb, full_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

    return img_rgb, detected_texts


# --- Streamlit UI ---
st.title("📚 Library Book Spine Detection & OCR")
st.markdown("Upload an image of a bookshelf, and this app will detect book spines and read the titles using OCR.")

# Load the model
model = load_roboflow_model()

# Initialize session state for history
if 'history' not in st.session_state:
    st.session_state.history = []


# Main container
if model:
    uploaded_file = st.file_uploader("Choose a bookshelf image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Image.", use_column_width=True)
        
        if st.button("✨ Get Results"):
            with st.spinner("Detecting spines and reading text..."):
                processed_image, detected_texts = get_spines_and_text(uploaded_file, model)
                
                if processed_image is not None:
                    # Display results
                    st.subheader("Processed Image")
                    st.image(processed_image, caption="Detected Spines.", use_column_width=True)
                    
                    st.subheader("Extracted Titles")
                    if detected_texts:
                        for text in detected_texts:
                            st.write(f"- {text}")
                    else:
                        st.write("No text could be extracted from the detected spines.")
                        
                    # Save to history
                    # Convert processed image to bytes to store in session state
                    pil_img = Image.fromarray(processed_image)
                    buf = io.BytesIO()
                    pil_img.save(buf, format="PNG")
                    byte_im = buf.getvalue()
                    
                    st.session_state.history.insert(0, {
                        "image": byte_im,
                        "texts": detected_texts
                    })
                else:
                    st.error("Could not process the image.")

# History Section
if len(st.session_state.history) > 0:
    st.write("---")
    st.subheader("📜 History")
    
    for i, record in enumerate(st.session_state.history):
        with st.expander(f"Result {i+1} - ({len(record['texts'])} titles found)"):
            st.image(record["image"], use_column_width=True)
            st.write("**Detected Text:**")
            if record["texts"]:
                for text in record["texts"]:
                    st.write(f"- {text}")
            else:
                st.write("No text was extracted.")