import os
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
from pillow_heif import register_heif_opener

register_heif_opener()

# --- Config ---
IMAGE_DIR = "./meter_photos"
OUTPUT_DIR = "./cnn_dataset/unsorted"
YOLO_MODEL_PATH = "./runs/detect/train/weights/best.pt"

# Your tuned parameters
UPSCALE = 1
BLUR = 13
BLOCK_SIZE = 91
C_VAL = 7
INVERT = True
# Your exact slicing boundaries (6 digits)
BOUNDS = [0.14, 0.26, 0.37, 0.48, 0.60, 0.73, 0.84]

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print("Loading YOLO...")
yolo = YOLO(YOLO_MODEL_PATH)

for filename in os.listdir(IMAGE_DIR):
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.heic')):
        continue
        
    filepath = os.path.join(IMAGE_DIR, filename)
    base_name = os.path.splitext(filename)[0]
    
    try:
        pil_image = Image.open(filepath).convert('RGB')
        img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"Skipping {filename}: {e}")
        continue

    results = yolo(img, verbose=False)
    if len(results[0].boxes) == 0:
        print(f"YOLO missed screen on {filename}")
        continue
        
    x1, y1, x2, y2 = map(int, results[0].boxes[0].xyxy[0])
    
    # 1. Crop
    crop = img[max(0, y1-2):min(img.shape[0], y2+2), max(0, x1-2):min(img.shape[1], x2+2)]
    
    # 2. Preprocess
    h, w = crop.shape[:2]
    upscaled = cv2.resize(crop, (w * UPSCALE, h * UPSCALE), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (BLUR, BLUR), 0)
    
    thresh_type = cv2.THRESH_BINARY_INV if INVERT else cv2.THRESH_BINARY
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, BLOCK_SIZE, C_VAL)
    
    # 3. Slice and Save
    h_t, w_t = thresh.shape
    for i in range(len(BOUNDS) - 1):
        start_x = int(BOUNDS[i] * w_t)
        end_x = int(BOUNDS[i+1] * w_t)
        
        digit_slice = thresh[:, start_x:end_x]
        
        # Standardize to 28x28 for the CNN
        digit_resized = cv2.resize(digit_slice, (28, 28), interpolation=cv2.INTER_AREA)
        
        save_path = os.path.join(OUTPUT_DIR, f"{base_name}_digit_{i+1}.png")
        cv2.imwrite(save_path, digit_resized)
        
print("Dataset generation complete. Check the ./cnn_dataset/unsorted folder.")
