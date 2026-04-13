import cv2
import pytesseract
import sqlite3
import os
import re
from datetime import datetime
import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener

# Register HEIF/HEIC support with Pillow
register_heif_opener()

# Configuration
IMAGE_DIR = "./meter_photos"
DB_PATH = "meter_data.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT UNIQUE,  -- Changed to TEXT for Python 3.12 compatibility
            reading REAL,
            state TEXT
        )
    ''')
    conn.commit()
    return conn

def get_photo_timestamp(image_path):
    """Extracts the true EXIF timestamp from the image metadata."""
    try:
        img = Image.open(image_path)
        exif = img.getexif()
        if exif:
            # Tag 36867 is DateTimeOriginal, 306 is DateTime
            for tag in [36867, 306]:
                if tag in exif:
                    date_str = exif[tag]
                    # Convert EXIF format 'YYYY:MM:DD HH:MM:SS' to ISO string
                    return datetime.strptime(date_str, '%Y:%m:%d %H:%M:%S').isoformat()
    except Exception as e:
        pass
    
    # Fallback to filesystem time if no EXIF exists
    return datetime.fromtimestamp(os.path.getmtime(image_path)).isoformat()

def extract_reading(image_path):
    """Basic image processing to help Tesseract read digital displays."""
    try:
        pil_image = Image.open(image_path).convert('RGB')
        img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"Error loading {image_path}: {e}")
        return None
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
    
    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789.'
    text = pytesseract.image_to_string(thresh, config=custom_config)
    
    match = re.search(r'\d+\.?\d*', text)
    if match:
        return float(match.group())
    return None

def process_directory(conn):
    cursor = conn.cursor()
    files = sorted(os.listdir(IMAGE_DIR))
    
    last_state = "Enter" 
    
    for filename in files:
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.heic')):
            filepath = os.path.join(IMAGE_DIR, filename)
            
            # Use the new EXIF extraction function
            timestamp_str = get_photo_timestamp(filepath)
            reading = extract_reading(filepath)
            
            if reading is not None:
                current_state = "Leave" if last_state == "Enter" else "Enter"
                
                try:
                    cursor.execute(
                        "INSERT INTO readings (timestamp, reading, state) VALUES (?, ?, ?)",
                        (timestamp_str, reading, current_state)
                    )
                    conn.commit()
                    print(f"Processed {filename}: {reading} kWh ({current_state}) at {timestamp_str}")
                    last_state = current_state
                except sqlite3.IntegrityError:
                    print(f"Skipped {filename}: Timestamp {timestamp_str} already in database.")
            else:
                print(f"Failed to read OCR for {filename}")

if __name__ == "__main__":
    conn = init_db()
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)
        print(f"Created {IMAGE_DIR}. Please drop some photos in there and run again.")
    else:
        process_directory(conn)
    conn.close()
