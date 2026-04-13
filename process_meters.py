import os
import sqlite3
import cv2
import numpy as np
from datetime import datetime
from PIL import Image
from pillow_heif import register_heif_opener
from ultralytics import YOLO

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

# Register HEIC support
register_heif_opener()

# --- 1. Configuration ---
IMAGE_DIR = "./meter_photos"
DB_PATH = "meter_data.db"
YOLO_MODEL_PATH = "./runs/detect/train/weights/best.pt"
CNN_MODEL_PATH = "./meter_cnn.pth"
CROP_DIR = "./meter_crops"
if not os.path.exists(CROP_DIR):
    os.makedirs(CROP_DIR)

# Preprocessing & Slicing parameters (From your tuner)
UPSCALE = 1
BLUR = 13
BLOCK_SIZE = 91
C_VAL = 7
INVERT = True
BOUNDS = [0.14, 0.26, 0.37, 0.48, 0.60, 0.73, 0.84]

# --- 2. CNN Architecture Definition ---
class MeterDigitCNN(nn.Module):
    def __init__(self, num_classes=11):
        super(MeterDigitCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 32 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# --- 3. Load Models ---
print("Loading YOLO and Custom CNN models...")
yolo_model = YOLO(YOLO_MODEL_PATH)

checkpoint = torch.load(CNN_MODEL_PATH)
class_names = checkpoint['classes'] # This tells us which output node is which digit
cnn_model = MeterDigitCNN(num_classes=len(class_names))
cnn_model.load_state_dict(checkpoint['model_state_dict'])
cnn_model.eval() # Set to evaluation mode

# CNN Input Transformer
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# --- 4. Database & Logic Helpers ---
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT UNIQUE,
            reading REAL,
            state TEXT,
            image_file TEXT
        )
    ''')
    conn.commit()
    return conn

def get_photo_timestamp(image_path):
    try:
        img = Image.open(image_path)
        exif = img.getexif()
        if exif:
            for tag in [36867, 306]:
                if tag in exif:
                    return datetime.strptime(exif[tag], '%Y:%m:%d %H:%M:%S').isoformat()
    except Exception:
        pass
    return datetime.fromtimestamp(os.path.getmtime(image_path)).isoformat()

def resolve_reading(raw_reading, last_known_reading):
    """The Monotonic Nudge: Fixes single-digit hallucinations based on history."""
    if last_known_reading is None:
        return float(raw_reading)
        
    try:
        new_val = float(raw_reading)
    except ValueError:
        return None

    # Normal case: slightly higher than last reading
    if last_known_reading <= new_val <= last_known_reading + 50:
        return new_val
        
    # Anomaly Detected: CNN hallucinated a digit
    print(f"  [Anomaly] Raw: {new_val} | Last: {last_known_reading}. Attempting correction...")
    
    # Convert both to strings of equal length to compare
    old_str = f"{last_known_reading:07.1f}"
    new_str = f"{new_val:07.1f}"
    
    corrected_str = list(new_str)
    
    # Assume the highest order digits (the ones that rarely change) should match the old reading
    for i in range(len(old_str) - 3): 
        if new_str[i] != old_str[i]:
            corrected_str[i] = old_str[i]
            
    corrected_val = float("".join(corrected_str))
    
    if corrected_val >= last_known_reading:
        print(f"  [Corrected] Replaced leading digits to get {corrected_val}")
        return corrected_val
    else:
        print(f"  [Failed] Could not confidently correct. Returning original.")
        return new_val

# --- 5. The Core Extraction Pipeline ---
def extract_reading(image_path):
    pil_image = Image.open(image_path).convert('RGB')
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    # 1. YOLO Detect
    results = yolo_model(img, verbose=False)
    if len(results[0].boxes) == 0:
        return None, None
        
    x1, y1, x2, y2 = map(int, results[0].boxes[0].xyxy[0])
    crop = img[max(0, y1-2):min(img.shape[0], y2+2), max(0, x1-2):min(img.shape[1], x2+2)]

    # 2. Preprocess
    h, w = crop.shape[:2]
    upscaled = cv2.resize(crop, (w * UPSCALE, h * UPSCALE), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (BLUR, BLUR), 0)
    thresh_type = cv2.THRESH_BINARY_INV if INVERT else cv2.THRESH_BINARY
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, BLOCK_SIZE, C_VAL)

    # 3. Slice and Predict
    h_t, w_t = thresh.shape
    predicted_digits = []
    
    for i in range(len(BOUNDS) - 1):
        start_x = int(BOUNDS[i] * w_t)
        end_x = int(BOUNDS[i+1] * w_t)
        digit_slice = thresh[:, start_x:end_x]
        
        # Prepare for CNN
        digit_resized = cv2.resize(digit_slice, (28, 28), interpolation=cv2.INTER_AREA)
        tensor_img = transform(digit_resized).unsqueeze(0) # Add batch dimension
        
        # Run inference
        with torch.no_grad():
            output = cnn_model(tensor_img)
            _, predicted_idx = torch.max(output, 1)
            pred_class = class_names[predicted_idx.item()]
            
            if pred_class != 'Blank':
                predicted_digits.append(pred_class)

    # 4. Format Output
    if len(predicted_digits) > 0:
        raw_string = "".join(predicted_digits)
        return raw_string, crop
    return None, crop

# --- 6. Execution Loop ---
def process_directory(conn):
    cursor = conn.cursor()
    files = sorted(os.listdir(IMAGE_DIR))
    
    last_state = "Enter" 
    # Get the absolute last reading from DB to initialize logic
    cursor.execute("SELECT reading FROM readings ORDER BY timestamp DESC LIMIT 1")
    row = cursor.fetchone()
    last_known_reading = row[0] if row else None

    for filename in files:
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.heic')):
            filepath = os.path.join(IMAGE_DIR, filename)
            
            timestamp_str = get_photo_timestamp(filepath)
            raw_reading, crop_img = extract_reading(filepath)
            
            if raw_reading is not None:
                final_reading = resolve_reading(raw_reading, last_known_reading)

                # If photo is taken between 4:00 AM and 12:59 PM -> Leave (Start Phantom Burn)
                # Otherwise -> Enter (Start Active Burn)
                dt_obj = datetime.fromisoformat(timestamp_str)
                current_state = "Leave" if 4 <= dt_obj.hour <= 12 else "Enter"

                # SAVE THE CROP FOR AUDITING
                base_name = os.path.splitext(filename)[0]
                crop_filename = f"crop_{base_name}.jpg"
                crop_path = os.path.join(CROP_DIR, crop_filename)
                
                # Write the image to disk
                cv2.imwrite(crop_path, crop_img)
                
                try:
                    cursor.execute(
                        "INSERT INTO readings (timestamp, reading, state, image_file) VALUES (?, ?, ?, ?)",
                        (timestamp_str, final_reading, current_state, crop_filename)
                    )
                    conn.commit()
                    print(f"✅ {filename}: {final_reading} kWh ({current_state})")
                    last_known_reading = final_reading
                    last_state = current_state
                except sqlite3.IntegrityError:
                    pass
            else:
                if crop_img is not None:
                    fail_path = os.path.join(CROP_DIR, f"FAILED_{filename}.jpg")
                    cv2.imwrite(fail_path, crop_img)
                print(f"❌ Failed to process {filename}")

if __name__ == "__main__":
    conn = init_db()
    process_directory(conn)
    conn.close()
    print("\n🎉 Pipeline Execution Complete!")
