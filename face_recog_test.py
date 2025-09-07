import numpy as np
import os
from datetime import datetime
import face_recognition
import pandas as pd

import cv2

def diagnose_image_for_face_recognition(image_path):
    # Case 1: Check if file exists
    if not os.path.exists(image_path):
        print(f"ERROR: File '{image_path}' does not exist")
        return None
        
    # Case 2: Try loading with OpenCV
    image = cv2.imread(image_path)
    if image is None:
        print(f"ERROR: OpenCV couldn't load '{image_path}' - file may be corrupted or in an unsupported format")
        return None
        
    # Case 3: Check image dimensions and channels
    print(f"Image shape: {image.shape}")
    if len(image.shape) < 3:
        print("WARNING: Image is grayscale (2D). Converting to 3D array...")
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        print("WARNING: Image has 4 channels (RGBA). Converting to RGB...")
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    else:
        print("Converting from BGR to RGB format...")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
    # Case 4: Check data type
    if image.dtype != np.uint8:
        print(f"WARNING: Image has data type {image.dtype}, converting to uint8...")
        image = image.astype(np.uint8)
    
    # Case 5: Check for empty or invalid dimensions
    if image.size == 0 or any(dim == 0 for dim in image.shape):
        print("ERROR: Image has invalid dimensions (empty array)")
        return None
        
    # Attempt face detection
    try:
        print("Attempting face detection...")
        face_locations = face_recognition.face_locations(image)
        print(f"Success! Found {len(face_locations)} faces")
        
        # If we found faces, try encoding them
        if face_locations:
            try:
                face_encodings = face_recognition.face_encodings(image, face_locations)
                print(f"Successfully encoded {len(face_encodings)} faces")
            except Exception as e:
                print(f"ERROR in face_encodings: {str(e)}")
        
        return image, face_locations
    except Exception as e:
        print(f"ERROR in face_locations: {str(e)}")
        return None

diagnose_image_for_face_recognition(r'static\student_images\1\image_2.jpg')