
import streamlit as st
from PIL import Image, ImageDraw
import io, time, json
# import your detection_call and OCR functions here

st.title("Library Book Spine Detector + OCR")

uploaded = st.file_uploader("Upload shelf image", type=['jpg','jpeg','png'])
if uploaded:
    st.image(uploaded, caption="Uploaded image", use_column_width=True)

if st.button("Result") and uploaded:
    img = Image.open(io.BytesIO(uploaded.read())).convert('RGB')
    # 1) call detection: boxes = call_roboflow_api(img)  # implement this
    # boxes example: [{'x1':..., 'y1':..., 'x2':..., 'y2':..., 'confidence':0.9}, ...]
    boxes = call_roboflow_api(img)  # implement with requests to Roboflow
    draw = ImageDraw.Draw(img)
    all_texts = []
    for b in boxes:
        crop = img.crop((b['x1'], b['y1'], b['x2'], b['y2']))
        texts, raw = ocr_from_pil(crop)  # use EasyOCR function above
        all_texts.append({'box': b, 'texts': texts})
        draw.rectangle([b['x1'], b['y1'], b['x2'], b['y2']], outline='red', width=3)
    st.image(img, caption="Detections", use_column_width=True)
    st.write(all_texts)

    # Save to history (simple JSON file or sqlite)
    entry = {'time': time.time(), 'filename': uploaded.name, 'results': all_texts}
    try:
        with open('history.json','r') as f:
            hist = json.load(f)
    except:
        hist = []
    hist.append(entry)
    with open('history.json','w') as f:
        json.dump(hist, f)
    st.success("Saved to history")
