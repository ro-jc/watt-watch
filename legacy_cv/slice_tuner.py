import streamlit as st
import cv2
import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener
from ultralytics import YOLO

register_heif_opener()

st.set_page_config(layout="wide")
st.title("✂️ Advanced YOLO Auto-Crop & Slicer")

@st.cache_resource
def load_yolo_model():
    return YOLO('./runs/detect/train/weights/best.pt')

try:
    yolo_model = load_yolo_model()
except Exception as e:
    st.sidebar.error(f"Failed to load YOLO: {e}")
    st.stop()

# --- SIDEBAR CONTROLS ---
st.sidebar.markdown("### 1. Advanced Preprocessing")
upscale_factor = st.sidebar.slider("Upscale Factor", 1, 5, 1, help="Enlarges the tiny crop so thresholding works better.")
blur_kernel = st.sidebar.slider("Gaussian Blur Size", 1, 50, 13, step=2, help="Smooths out LCD grain (Must be an odd number).")

st.sidebar.markdown("**Adaptive Threshold Settings**")
block_size = st.sidebar.slider("Neighborhood Block Size", 3, 100, 91, step=2, help="Size of the local area to calculate threshold.")
c_value = st.sidebar.slider("C Constant", 0, 20, 7, help="Subtracts from the calculated mean. Higher = thinner lines.")
invert = st.sidebar.checkbox("Invert Colors (White numbers)", value=True)

st.sidebar.markdown("### 2. Slicing Ratios")
# Pre-populated with your exact ratios!
margins = st.sidebar.text_input("Slice boundaries", "0.14, 0.26, 0.37, 0.48, 0.6, 0.73, 0.84")

# --- MAIN APP ---
uploaded_file = st.file_uploader("Upload a RAW meter image", type=['heic', 'jpg', 'jpeg', 'png'])

if uploaded_file:
    pil_image = Image.open(uploaded_file).convert('RGB')
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    results = yolo_model(img, verbose=False)
    boxes = results[0].boxes
    
    if len(boxes) == 0:
        st.error("YOLO failed to detect the screen.")
    else:
        x1, y1, x2, y2 = map(int, boxes[0].xyxy[0])
        pad = 2
        start_y = max(0, y1 - pad)
        end_y = min(img.shape[0], y2 + pad)
        start_x = max(0, x1 - pad)
        end_x = min(img.shape[1], x2 + pad)
        
        screen_crop = img[start_y:end_y, start_x:end_x]
        
        st.markdown("### 1. YOLO Extraction")
        st.image(cv2.cvtColor(screen_crop, cv2.COLOR_BGR2RGB), caption="Raw Auto-Crop", width=600)
        
        # --- THE NEW PIPELINE ---
        # 1. Upscale
        h, w = screen_crop.shape[:2]
        upscaled = cv2.resize(screen_crop, (w * upscale_factor, h * upscale_factor), interpolation=cv2.INTER_CUBIC)
        
        # 2. Grayscale & Blur
        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
        
        # 3. Adaptive Thresholding
        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        thresh = cv2.adaptiveThreshold(
            blurred, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            thresh_type, 
            block_size, 
            c_value
        )
        
        h_t, w_t = thresh.shape
        
        try:
            bounds = sorted([float(x.strip()) for x in margins.split(',') if x.strip()])
        except ValueError:
            bounds = []
            
        if bounds:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("### 2. Slicing Preview")
                preview = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
                for b in bounds:
                    x_pos = int(b * w_t)
                    cv2.line(preview, (x_pos, 0), (x_pos, h_t), (0, 0, 255), 2)
                st.image(preview, caption="Upscaled, Blurred, and Adaptively Thresholded", use_container_width=True)

            with col2:
                st.markdown("### 3. Extracted CNN Inputs")
                num_digits = len(bounds) - 1
                if num_digits > 0:
                    cols = st.columns(num_digits)
                    for i in range(num_digits):
                        start_x_slice = int(bounds[i] * w_t)
                        end_x_slice = int(bounds[i+1] * w_t)
                        
                        digit_crop = thresh[:, start_x_slice:end_x_slice]
                        
                        with cols[i]:
                            st.image(digit_crop, use_container_width=True)
                            st.caption(f"Digit {i+1}")
