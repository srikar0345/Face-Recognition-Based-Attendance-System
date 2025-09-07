import numpy as np
import os
from datetime import datetime
import face_recognition
import pandas as pd

import cv2



class FaceRecognitionSystem:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.known_face_encodings = []
        self.known_face_names = []
        self.load_known_faces()

    def load_known_faces(self):
        """Load known faces from the student_images directory"""
        students_df = pd.read_excel('data/students.xlsx')
        for _, row in students_df.iterrows():
            image_path = row['Image Path']
            if os.path.exists(image_path):
                image = face_recognition.load_image_file(image_path)
                face_encoding = face_recognition.face_encodings(image)[0]
                self.known_face_encodings.append(face_encoding)
                self.known_face_names.append(row['Student ID'])

    def detect_faces(self, image):
        """Detect faces using Haar Cascade"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        return faces

    def diagnose_image_for_face_recognition(self, image_path):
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

    # Usage:

    def recognize_face(self, image):
        """Recognize faces using face_recognition library"""
        face_locations = face_recognition.face_locations(image)
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        recognized_students = []
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
            if True in matches:
                first_match_index = matches.index(True)
                student_id = self.known_face_names[first_match_index]
                recognized_students.append(student_id)
        
        return recognized_students

    def mark_attendance(self, image_path, class_name):
        """Mark attendance for students in the image"""
        result = self.diagnose_image_for_face_recognition(image_path)
        print(result)
        image = cv2.imread(image_path)
        if image is None:
            return False, "Error: Could not read image"
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Detect faces using Haar Cascade
        faces = self.detect_faces(image)
        if len(faces) == 0:
            return False, "No faces detected in the image"
        else:
            print('count ', len(faces))
        # Recognize faces
        recognized_students = self.recognize_face(image)
        
        # Update attendance in Excel
        attendance_df = pd.read_excel('data/attendance.xlsx')
        current_date = datetime.now().strftime('%Y-%m-%d')
        
        for student_id in recognized_students:
            students_df = pd.read_excel('data/students.xlsx')
            student_name = students_df[students_df['Student ID'] == student_id]['Name'].iloc[0]
            
            new_record = {
                'Date': current_date,
                'Student ID': student_id,
                'Name': student_name,
                'Status': 'Present',
                'Class': class_name
            }
            attendance_df = attendance_df.append(new_record, ignore_index=True)
        
        attendance_df.to_excel('data/attendance.xlsx', index=False)
        return True, f"Attendance marked for {len(recognized_students)} students"

    def train_model(self, student_id, student_name, class_name, image_paths):
        """Train the model with a new student's face"""
        if not isinstance(image_paths, list):
            image_paths = [image_paths]
            
        for image_path in image_paths:
            if not os.path.exists(image_path):
                return False, f"Error: Image file not found: {image_path}"

        # Save student information to Excel
        students_df = pd.read_excel('data/students.xlsx')
        new_student = pd.DataFrame([{
            'Student ID': student_id,
            'Name': student_name,
            'Class': class_name,
            'Image Path': ','.join(image_paths)
        }])
        students_df = pd.concat([students_df, new_student], ignore_index=True)
        students_df.to_excel('data/students.xlsx', index=False)

        # Update face recognition system with all images
        for image_path in image_paths:
            image = face_recognition.load_image_file(image_path)
            face_encodings = face_recognition.face_encodings(image)
            if face_encodings:
                self.known_face_encodings.append(face_encodings[0])
                self.known_face_names.append(student_id)

        return True, "Model trained successfully"

    def get_attendance_stats(self, student_id=None, class_name=None):
        """Get attendance statistics"""
        attendance_df = pd.read_excel('data/attendance.xlsx')
        
        if student_id:
            student_attendance = attendance_df[attendance_df['Student ID'] == student_id]
            total_classes = len(student_attendance)
            classes_attended = len(student_attendance[student_attendance['Status'] == 'Present'])
            attendance_rate = (classes_attended / total_classes * 100) if total_classes > 0 else 0
            return {
                'total_classes': total_classes,
                'classes_attended': classes_attended,
                'attendance_rate': round(attendance_rate, 2)
            }
        
        elif class_name:
            class_attendance = attendance_df[attendance_df['Class'] == class_name]
            total_students = len(class_attendance['Student ID'].unique())
            present_students = len(class_attendance[class_attendance['Status'] == 'Present']['Student ID'].unique())
            attendance_rate = (present_students / total_students * 100) if total_students > 0 else 0
            return {
                'total_students': total_students,
                'present_students': present_students,
                'attendance_rate': round(attendance_rate, 2)
            }
        
        return None 