from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify, session
import os
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import face_recognition
from PIL import Image
import matplotlib.pyplot as plt
import io
from face_recognition_module import FaceRecognitionSystem
from functools import wraps
import pickle
import base64
import albumentations as A
from albumentations.pytorch import ToTensorV2

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

# Create necessary directories if they don't exist
os.makedirs('static/student_images', exist_ok=True)
os.makedirs('static/attendance', exist_ok=True)
os.makedirs('static/analysis', exist_ok=True)

# Excel file paths
STUDENTS_FILE = 'data/students.xlsx'
FACULTY_FILE = 'data/faculty.xlsx'
ATTENDANCE_FILE = 'data/attendance.xlsx'
ADMIN_FILE = 'data/admin.xlsx'

# Create data directory and Excel files if they don't exist
os.makedirs('data', exist_ok=True)
if not os.path.exists(STUDENTS_FILE):
    pd.DataFrame(columns=['Student ID', 'Name', 'Class', 'Image Path', 'Password']).to_excel(STUDENTS_FILE, index=False)
if not os.path.exists(FACULTY_FILE):
    pd.DataFrame(columns=['Faculty ID', 'Name', 'Department', 'Email', 'Password']).to_excel(FACULTY_FILE, index=False)
if not os.path.exists(ATTENDANCE_FILE):
    pd.DataFrame(columns=['Date', 'Student ID', 'Name', 'Status', 'Class']).to_excel(ATTENDANCE_FILE, index=False)
if not os.path.exists(ADMIN_FILE):
    pd.DataFrame(columns=['Admin ID', 'Username', 'Password']).to_excel(ADMIN_FILE, index=False)
    # Create default admin account
    admin_df = pd.DataFrame({
        'Admin ID': ['ADMIN001'],
        'Username': ['admin'],
        'Password': ['admin123']  # In production, use hashed passwords
    })
    admin_df.to_excel(ADMIN_FILE, index=False)

# Initialize face recognition system
face_system = FaceRecognitionSystem()

# Login required decorator
def login_required(role):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'user_id' not in session or session.get('role') != role:
                flash('Please login first', 'error')
                return redirect(url_for(f'{role}_login'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/student/login', methods=['GET', 'POST'])
def student_login():
    if request.method == 'POST':
        student_id = request.form.get('student_id')
        password = request.form.get('password')
        
        students_df = pd.read_excel(STUDENTS_FILE)
        student = students_df[students_df['Student ID'] == student_id]
        
        if not student.empty and student['Password'].iloc[0] == password:  # In production, use hashed passwords
            session['user_id'] = student_id
            session['role'] = 'student'
            return redirect(url_for('student_dashboard'))
        else:
            flash('Invalid credentials', 'error')
    
    return render_template('student_login.html')

@app.route('/faculty/login', methods=['GET', 'POST'])
def faculty_login():
    if request.method == 'POST':
        faculty_id = request.form.get('faculty_id')
        password = request.form.get('password')
        
        faculty_df = pd.read_excel(FACULTY_FILE)
        faculty = faculty_df[faculty_df['Faculty ID'] == faculty_id]
        
        if not faculty.empty and faculty['Password'].iloc[0] == password:  # In production, use hashed passwords
            session['user_id'] = faculty_id
            session['role'] = 'faculty'
            return redirect(url_for('teacher_dashboard'))
        else:
            flash('Invalid credentials', 'error')
    
    return render_template('faculty_login.html')

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        admin_id = request.form.get('admin_id')
        password = request.form.get('password')
        
        admin_df = pd.read_excel(ADMIN_FILE)
        admin = admin_df[admin_df['Admin ID'] == admin_id]
        
        if not admin.empty and admin['Password'].iloc[0] == password:  # In production, use hashed passwords
            session['user_id'] = admin_id
            session['role'] = 'admin'
            return redirect(url_for('admin_dashboard'))
        else:
            flash('Invalid credentials', 'error')
    
    return render_template('admin_login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/student')
@login_required('student')
def student_dashboard():
    student_id = session['user_id']
    
    # Get attendance statistics
    stats = face_system.get_attendance_stats(student_id=student_id)
    
    # Get attendance history
    attendance_df = pd.read_excel(ATTENDANCE_FILE)
    student_attendance = attendance_df[attendance_df['Student ID'] == student_id].to_dict('records')
    
    return render_template('student_dashboard.html',
                         total_classes=stats['total_classes'],
                         classes_attended=stats['classes_attended'],
                         attendance_rate=stats['attendance_rate'],
                         attendance_history=student_attendance)

@app.route('/teacher')
@login_required('faculty')
def teacher_dashboard():
    # Get classes from students data
    students_df = pd.read_excel(STUDENTS_FILE)
    classes = students_df['Class'].unique().tolist()
    
    # Get today's attendance
    attendance_df = pd.read_excel(ATTENDANCE_FILE)
    today = datetime.now().strftime('%Y-%m-%d')
    today_attendance = attendance_df[attendance_df['Date'] == today].to_dict('records')
    
    # Get attendance counts
    present_count = len(attendance_df[attendance_df['Date'] == today][attendance_df['Status'] == 'Present'])
    absent_count = len(attendance_df[attendance_df['Date'] == today][attendance_df['Status'] == 'Absent'])
    
    # Get monthly attendance data for chart
    monthly_data = attendance_df.groupby('Date')['Status'].apply(lambda x: (x == 'Present').mean() * 100).reset_index()
    monthly_dates = monthly_data['Date'].tolist()
    monthly_rates = monthly_data['Status'].tolist()
    
    return render_template('teacher_dashboard.html',
                         classes=classes,
                         today_attendance=today_attendance,
                         present_count=present_count,
                         absent_count=absent_count,
                         monthly_dates=monthly_dates,
                         monthly_rates=monthly_rates)

@app.route('/admin')
@login_required('admin')
def admin_dashboard():
    # Get total counts
    students_df = pd.read_excel(STUDENTS_FILE)
    faculty_df = pd.read_excel(FACULTY_FILE)
    attendance_df = pd.read_excel(ATTENDANCE_FILE)
    
    total_students = len(students_df)
    total_faculty = len(faculty_df)
    avg_attendance = (attendance_df['Status'] == 'Present').mean() * 100
    
    # Get attendance trend data
    attendance_trend = attendance_df.groupby('Date')['Status'].apply(lambda x: (x == 'Present').mean() * 100).reset_index()
    attendance_dates = attendance_trend['Date'].tolist()
    attendance_rates = attendance_trend['Status'].tolist()
    
    # Get class distribution data
    class_distribution = students_df['Class'].value_counts()
    class_names = class_distribution.index.tolist()
    class_counts = class_distribution.values.tolist()
    
    return render_template('admin_dashboard.html',
                         active_page='dashboard',
                         total_students=total_students,
                         total_faculty=total_faculty,
                         avg_attendance=round(avg_attendance, 2),
                         attendance_dates=attendance_dates,
                         attendance_rates=attendance_rates,
                         class_names=class_names,
                         class_counts=class_counts)

# Add image augmentation pipeline
def create_augmentation_pipeline():
    return A.Compose([
        A.RandomBrightnessContrast(p=0.5),
        A.RandomGamma(p=0.5),
        A.GaussNoise(p=0.5),
        A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=0.5),
        A.GridDistortion(p=0.5),
        A.OpticalDistortion(distort_limit=1, p=0.5),
        A.Affine(scale=(0.9, 1.1), rotate=(-45, 45), translate_percent=(-0.1, 0.1), p=0.5),
        A.OneOf([
            A.GaussNoise(p=1),
            A.GaussianBlur(p=1),
            A.MotionBlur(p=1),
            A.MedianBlur(blur_limit=3, p=1),
        ], p=0.3),
        A.OneOf([
            A.RandomBrightnessContrast(p=1),
            A.RandomGamma(p=1),
            A.HueSaturationValue(p=1),
        ], p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

def augment_image(image, num_augmentations):
    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    transform = create_augmentation_pipeline()
    augmented_images = []
    
    for _ in range(num_augmentations):
        augmented = transform(image=image)
        augmented_images.append(augmented['image'])
    
    return augmented_images

@app.route('/admin/register_student', methods=['GET', 'POST'])
@login_required('admin')
def register_student():
    if request.method == 'POST':
        student_id = request.form.get('student_id')
        student_name = request.form.get('student_name')
        class_name = request.form.get('class')
        password = request.form.get('password')
        
        # Create student directory
        student_dir = os.path.join('static/student_images', student_id)
        os.makedirs(student_dir, exist_ok=True)
        
        # Handle camera captured images
        captured_images = request.form.getlist('captured_images[]')
        uploaded_images = request.files.getlist('student_images')
        
        all_images = []
        
        print('# Process captured images', len(all_images))
        for img_data in captured_images:
            if img_data:
                # Remove data URL prefix
                img_data = img_data.split(',')[1]
                img_bytes = base64.b64decode(img_data)
                img = Image.open(io.BytesIO(img_bytes))
                all_images.append(img)
        
        print('# Process uploaded images', len(all_images))
        for img_file in uploaded_images:
            if img_file.filename:
                img = Image.open(img_file)
                all_images.append(img)
        
        print('both', all_images)
        if not all_images:
            flash('No images provided', 'error')
            return redirect(url_for('register_student'))
        
        # Calculate how many augmented images we need
        num_augmentations = 20 - len(all_images)
        if num_augmentations > 0:
            # Augment each original image
            for img in all_images:
                augmented = augment_image(img, num_augmentations // len(all_images) + 1)
                all_images.extend(augmented)
        
        print('# Save all images', len(all_images))
        image_paths = []
        for i, img in enumerate(all_images[:20]):  # Limit to 20 images
            img_path = os.path.join(student_dir, f'image_{i+1}.jpg')
            # Convert PIL Image to numpy array for OpenCV
            if isinstance(img, Image.Image):
                img = np.array(img)
            cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            image_paths.append(img_path)
        
        # Save student information
        students_df = pd.read_excel(STUDENTS_FILE)
        new_student = pd.DataFrame([{
            'Student ID': student_id,
            'Name': student_name,
            'Class': class_name,
            'Image Path': ','.join(image_paths),
            'Password': password
        }])
        students_df = pd.concat([students_df, new_student], ignore_index=True)
        students_df.to_excel(STUDENTS_FILE, index=False)
        
        # Train model with new student
        success, message = face_system.train_model(student_id, student_name, class_name, image_paths)
        
        if success:
            flash('Student registered successfully', 'success')
        else:
            flash(message, 'error')
        
        return redirect(url_for('manage_students'))
    
    return render_template('admin_dashboard.html', active_page='register_student')

@app.route('/admin/register_faculty', methods=['GET', 'POST'])
@login_required('admin')
def register_faculty():
    if request.method == 'POST':
        faculty_id = request.form.get('faculty_id')
        name = request.form.get('faculty_name')
        department = request.form.get('department')
        email = request.form.get('email')
        password = request.form.get('password')
        
        faculty_df = pd.read_excel(FACULTY_FILE)
        new_faculty = pd.DataFrame([{
            'Faculty ID': faculty_id,
            'Name': name,
            'Department': department,
            'Email': email,
            'Password': password
        }])
        faculty_df = pd.concat([faculty_df, new_faculty], ignore_index=True)
        faculty_df.to_excel(FACULTY_FILE, index=False)
        
        flash('Faculty registered successfully', 'success')
        return redirect(url_for('manage_faculty'))
    
    return render_template('admin_dashboard.html', active_page='register_faculty')

@app.route('/admin/manage_students')
@login_required('admin')
def manage_students():
    students_df = pd.read_excel(STUDENTS_FILE)
    students = students_df.to_dict('records')
    return render_template('admin_dashboard.html', active_page='manage_students', students=students)

@app.route('/admin/manage_faculty')
@login_required('admin')
def manage_faculty():
    faculty_df = pd.read_excel(FACULTY_FILE)
    faculty_list = faculty_df.to_dict('records')
    return render_template('admin_dashboard.html', active_page='manage_faculty', faculty_list=faculty_list)

@app.route('/admin/reports')
@login_required('admin')
def admin_reports():
    students_df = pd.read_excel(STUDENTS_FILE)
    students = students_df.to_dict('records')
    return render_template('admin_dashboard.html', active_page='reports', students=students)

@app.route('/admin/student_report/<student_id>/<date_range>')
@login_required('admin')
def student_report(student_id, date_range):
    attendance_df = pd.read_excel(ATTENDANCE_FILE)
    student_attendance = attendance_df[attendance_df['Student ID'] == student_id]
    
    # Filter by date range
    if date_range == 'week':
        start_date = pd.Timestamp.now() - pd.Timedelta(days=7)
    elif date_range == 'month':
        start_date = pd.Timestamp.now() - pd.Timedelta(days=30)
    else:  # year
        start_date = pd.Timestamp.now() - pd.Timedelta(days=365)
    
    filtered_attendance = student_attendance[student_attendance['Date'] >= start_date]
    
    # Calculate daily attendance rates
    daily_rates = filtered_attendance.groupby('Date')['Status'].apply(lambda x: (x == 'Present').mean() * 100).reset_index()
    
    return jsonify({
        'dates': daily_rates['Date'].tolist(),
        'rates': daily_rates['Status'].tolist()
    })

@app.route('/admin/delete_student/<student_id>', methods=['POST'])
@login_required('admin')
def delete_student(student_id):
    try:
        # First get the student's image paths before deleting from DataFrame
        students_df = pd.read_excel(STUDENTS_FILE)
        student = students_df[students_df['Student ID'] == student_id]
        
        if not student.empty:
            # Get image paths before deleting the student
            image_paths = student['Image Path'].iloc[0].split(',')
            
            # Delete student images
            for img_path in image_paths:
                if os.path.exists(img_path):
                    os.remove(img_path)
            
            # Delete student directory if empty
            student_dir = os.path.join('static/student_images', student_id)
            if os.path.exists(student_dir):
                os.rmdir(student_dir)
            
            # Now remove the student from DataFrame
            students_df = students_df[students_df['Student ID'] != student_id]
            students_df.to_excel(STUDENTS_FILE, index=False)
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/admin/delete_faculty/<faculty_id>', methods=['POST'])
@login_required('admin')
def delete_faculty(faculty_id):
    try:
        faculty_df = pd.read_excel(FACULTY_FILE)
        faculty_df = faculty_df[faculty_df['Faculty ID'] != faculty_id]
        faculty_df.to_excel(FACULTY_FILE, index=False)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():
    if 'image' not in request.files:
        flash('No image uploaded', 'error')
        return redirect(url_for('teacher_dashboard'))
    
    image = request.files['image']
    class_name = request.form.get('class')
    
    if image.filename == '':
        flash('No image selected', 'error')
        return redirect(url_for('teacher_dashboard'))
    
    # Save the uploaded image
    image_path = os.path.join('static/attendance', f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{image.filename}")
    image.save(image_path)
    
    # Mark attendance using face recognition
    success, message = face_system.mark_attendance(image_path, class_name)
    
    if success:
        flash(message, 'success')
    else:
        flash(message, 'error')
    
    return redirect(url_for('teacher_dashboard'))

@app.route('/admin/train_model')
@login_required('admin')
def train_model_page():
    # Get list of students with their images
    students_df = pd.read_excel(STUDENTS_FILE)
    students = students_df.to_dict('records')
    
    # Check if model files exist
    # os.path.exists('models/haar_cascade.xml') and
    model_exists =  os.path.exists('models/lbph_model.xml')
    
    return render_template('admin_dashboard.html', 
                         active_page='train_model',
                         students=students,
                         model_exists=model_exists)

@app.route('/admin/train_model/start', methods=['POST'])
@login_required('admin')
def start_model_training():
    try:
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        
        # Initialize face detection
        print(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Initialize LBPH recognizer
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        
        # Prepare training data
        faces = []
        labels = []
        names = {}
        
        students_df = pd.read_excel(STUDENTS_FILE)
        print(students_df)
        for idx, student in students_df.iterrows():
            print('image path in db is ',student['Image Path'])     
            paths = student['Image Path'].split(',')
            for p in paths:
                print('p is ',p)
                if os.path.exists(p):
                    # print(student['Image Path'])   
                    # Read and preprocess image
                    img = cv2.imread(p)
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    # Detect faces
                    detected_faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                    # print(detected_faces)
                    for (x, y, w, h) in detected_faces:
                        face = gray[y:y+h, x:x+w]
                        # print(face)
                        faces.append(face)
                        labels.append(idx)
                        names[idx] = student['Name']
                else:
                    print('image path issue')
        if not faces:
            return jsonify({'success': False, 'message': 'No faces detected in student images'})
        
        # Train the model
        recognizer.train(faces, np.array(labels))
        
        # Save the model
        recognizer.save('models/lbph_model.xml')
        
        # Save the names mapping
        with open('models/names.pkl', 'wb') as f:
            pickle.dump(names, f)
        
        return jsonify({
            'success': True,
            'message': 'Model trained successfully',
            'total_faces': len(faces),
            'total_students': len(students_df)
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})
# import traceback 
# @app.route('/admin/train_model/test', methods=['POST'])
# @login_required('admin')
# def test_model():
#     try:
#         if 'test_image' not in request.files:
#             return jsonify({'success': False, 'message': 'No image uploaded'})
        
#         image = request.files['test_image']
#         if image.filename == '':
#             return jsonify({'success': False, 'message': 'No image selected'})
        
#         # Save test image
#         test_path = os.path.join('static/temp', f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
#         os.makedirs('static/temp', exist_ok=True)
#         image.save(test_path)
        
#         # Load the trained model
#         recognizer = cv2.face.LBPHFaceRecognizer_create()
#         recognizer.read('models/lbph_model.xml')
        
#         # Load names mapping
#         with open('models/names.pkl', 'rb') as f:
#             names = pickle.load(f)
        
#         # Read and process test image
#         img = cv2.imread(test_path)
#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
#         # Detect faces
#         face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#         faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
#         results = []
#         for (x, y, w, h) in faces:
#             face = gray[y:y+h, x:x+w]
#             label, confidence = recognizer.predict(face)
            
#             if confidence < 70:  # Confidence threshold
#                 name = names.get(label, 'Unknown')
#                 results.append({
#                     'name': name,
#                     'confidence': round(100 - confidence, 2),
#                     'position': {'x': x, 'y': y, 'w': w, 'h': h}
#                 })
        
#         # Clean up test image
#         os.remove(test_path)
        
#         return jsonify({
#             'success': True,
#             'results': results,
#             'total_faces': len(faces),
#             'recognized_faces': len(results)
#         })
        
#     except Exception as e:
#         traceback.print_exc()
#         return jsonify({'success': False, 'message': str(e)})


import os
import cv2
import pickle
import traceback
from datetime import datetime
from flask import jsonify, request
from functools import wraps

def convert_np_to_native(data):
    """Convert numpy types to native Python types."""
    if isinstance(data, (int, float)):  # Check if it's a native int or float
        return data
    if isinstance(data, np.integer):
        return int(data)
    if isinstance(data, np.floating):
        return float(data)
    if isinstance(data, list):
        return [convert_np_to_native(item) for item in data]
    if isinstance(data, dict):
        return {key: convert_np_to_native(value) for key, value in data.items()}
    return data

@app.route('/admin/train_model/test', methods=['POST'])
@login_required('admin')
def test_model():
    try:
        if 'test_image' not in request.files:
            return jsonify({'success': False, 'message': 'No image uploaded'})
        
        image = request.files['test_image']
        if image.filename == '':
            return jsonify({'success': False, 'message': 'No image selected'})
        
        # Save test image
        test_path = os.path.join('static/temp', f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
        os.makedirs('static/temp', exist_ok=True)
        image.save(test_path)
        
        # Load the trained model
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read('models/lbph_model.xml')
        
        # Load names mapping
        with open('models/names.pkl', 'rb') as f:
            names = pickle.load(f)
        
        # Read and process test image
        img = cv2.imread(test_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        results = []
        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            label, confidence = recognizer.predict(face)
            
            if confidence < 70:  # Confidence threshold
                name = names.get(label, 'Unknown')
                results.append({
                    'name': name,
                    'confidence': round(100 - convert_np_to_native(confidence), 2),  # Convert confidence
                    'position': {'x': x, 'y': y, 'w': w, 'h': h}
                })
        
        # Clean up test image
        os.remove(test_path)
        
        # Convert numpy types to native Python types in the results and total_faces
        return jsonify({
            'success': True,
            'results': [convert_np_to_native(result) for result in results],
            'total_faces': len(faces),
            'recognized_faces': len(results)
        })
        
    except Exception as e:
        traceback.print_exc()  # Optionally log the pip inexception for debugging purposes
        return jsonify({'success': False, 'message': str(e)})


if __name__ == '__main__':
    app.run(debug=True) 