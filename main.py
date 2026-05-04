import cv2
import os
import time
import numpy as np
from ultralytics import YOLO

# ---------- PREPROCESS ----------
def preprocess_image(img):
    img = cv2.resize(img, None, fx=1.5, fy=1.5)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return img


# ---------- PATHS ----------
script_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_dir, "input", "hiddenfacesgroupphotos.jpg")
config = os.path.join(script_dir, "deploy.prototxt")
model = os.path.join(script_dir, "res10_300x300_ssd_iter_140000.caffemodel")
yunet_model = os.path.join(script_dir, "face_detection_yunet_2023mar.onnx")

# ---------- LOAD IMAGE ----------
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found")
    exit()

image = preprocess_image(image)

# ---------- OUTPUT ----------
output_dir = os.path.join(script_dir, "output")
os.makedirs(output_dir, exist_ok=True)

# ---------- SET ACTUAL COUNT ----------
actual_faces = 15


# ---------- 1. HAAR ----------
def haar_method(img):
    start = time.time()

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.05, 3)

    output = img.copy()
    for (x,y,w,h) in faces:
        cv2.rectangle(output, (x,y), (x+w,y+h), (0,255,0), 2)

    count = len(faces)
    end = time.time()

    acc = min((count/actual_faces)*100, 100)

    cv2.putText(output, f"Haar: {count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imwrite(os.path.join(output_dir, "haar.jpg"), output)

    return count, end-start, acc


# ---------- 2. MEDIAPIPE ----------
# Removed: New MediaPipe API (0.10.33) requires downloading model files separately
# For simplicity, using Haar, DNN, and YuNet methods instead


# ---------- 3. DNN ----------
def dnn_method(img):
    start = time.time()

    net = cv2.dnn.readNetFromCaffe(config, model)

    h, w = img.shape[:2]

    blob = cv2.dnn.blobFromImage(img, 1.0, (300,300),
                                 (104.0,177.0,123.0))

    net.setInput(blob)
    detections = net.forward()

    boxes = []
    confidences = []

    for i in range(detections.shape[2]):
        confidence = detections[0,0,i,2]

        if confidence > 0.25:
            box = detections[0,0,i,3:7] * [w,h,w,h]
            (x1,y1,x2,y2) = box.astype("int")

            boxes.append([x1, y1, x2-x1, y2-y1])
            confidences.append(float(confidence))

    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.25, 0.3)

    output = img.copy()
    count = 0

    if len(indices) > 0:
        for i in indices.flatten():
            x,y,w_box,h_box = boxes[i]
            cv2.rectangle(output, (x,y), (x+w_box,y+h_box), (255,0,255), 2)
            count += 1

    end = time.time()
    acc = min((count/actual_faces)*100, 100)

    cv2.putText(output, f"DNN: {count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,255), 2)

    cv2.imwrite(os.path.join(output_dir, "dnn.jpg"), output)

    return count, end-start, acc


# ---------- 4. YUNET ----------
def yunet_method(img):
    start = time.time()

    h, w = img.shape[:2]

    detector = cv2.FaceDetectorYN.create(
        yunet_model, "", (w, h)
    )

    detector.setScoreThreshold(0.5)

    _, detections = detector.detect(img)

    output = img.copy()
    count = 0

    if detections is not None:
        for det in detections:
            x,y,w_box,h_box = det[:4].astype(int)
            cv2.rectangle(output, (x,y), (x+w_box,y+h_box), (0,255,255), 2)
            count += 1

    end = time.time()
    acc = min((count/actual_faces)*100, 100)

    cv2.putText(output, f"YuNet: {count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imwrite(os.path.join(output_dir, "yunet.jpg"), output)

    return count, end-start, acc


# ---------- 5. LBP CASCADE ----------
def lbp_cascade_method(img):
    start = time.time()

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
    )

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    output = img.copy()
    for (x,y,w,h) in faces:
        cv2.rectangle(output, (x,y), (x+w,y+h), (255,255,0), 2)

    count = len(faces)
    end = time.time()
    acc = min((count/actual_faces)*100, 100)

    cv2.putText(output, f"Haar Alt2: {count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

    cv2.imwrite(os.path.join(output_dir, "lbp.jpg"), output)

    return count, end-start, acc


# ---------- 6. HAAR ALT ----------
def haar_alt_method(img):
    start = time.time()

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml'
    )

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.05, 3)

    output = img.copy()
    for (x,y,w,h) in faces:
        cv2.rectangle(output, (x,y), (x+w,y+h), (0,255,128), 2)

    count = len(faces)
    end = time.time()
    acc = min((count/actual_faces)*100, 100)

    cv2.putText(output, f"Haar Alt: {count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,128), 2)

    cv2.imwrite(os.path.join(output_dir, "haar_alt.jpg"), output)

    return count, end-start, acc


# ---------- 7. HAAR ALT TREE ----------
def haar_alt_tree_method(img):
    start = time.time()

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_alt_tree.xml'
    )

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.05, 3)

    output = img.copy()
    for (x,y,w,h) in faces:
        cv2.rectangle(output, (x,y), (x+w,y+h), (128,0,255), 2)

    count = len(faces)
    end = time.time()
    acc = min((count/actual_faces)*100, 100)

    cv2.putText(output, f"Haar Alt2: {count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (128,0,255), 2)

    cv2.imwrite(os.path.join(output_dir, "haar_alt_tree.jpg"), output)

    return count, end-start, acc


# ---------- 8. PROFILE FACE DETECTION ----------
def profile_faces_method(img):
    start = time.time()
    
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    profile_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_profileface.xml'
    )
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect frontal faces
    frontal_faces = face_cascade.detectMultiScale(gray, 1.05, 3)
    # Detect profile faces
    profile_faces = profile_cascade.detectMultiScale(gray, 1.05, 3)
    
    # Combine both
    all_faces = np.vstack([frontal_faces, profile_faces]) if len(profile_faces) > 0 else frontal_faces
    
    output = img.copy()
    for (x,y,w,h) in all_faces:
        cv2.rectangle(output, (x,y), (x+w,y+h), (0, 165, 255), 2)
    
    count = len(all_faces)
    end = time.time()
    acc = min((count/actual_faces)*100, 100)
    
    cv2.putText(output, f"Profile: {count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
    
    cv2.imwrite(os.path.join(output_dir, "profile_faces.jpg"), output)
    
    return count, end-start, acc


# ---------- 9. EYE DETECTION ----------
def eye_detection_method(img):
    start = time.time()
    
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.05, 3)
    
    # Count unique faces based on eyes detection
    detected_faces = set()
    
    for (x,y,w,h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)
        
        # If we find 2 eyes, it's likely a face
        if len(eyes) >= 2:
            detected_faces.add((x,y,w,h))
    
    output = img.copy()
    for (x,y,w,h) in detected_faces:
        cv2.rectangle(output, (x,y), (x+w,y+h), (255, 165, 0), 2)
    
    count = len(detected_faces)
    end = time.time()
    acc = min((count/actual_faces)*100, 100)
    
    cv2.putText(output, f"Eyes: {count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 165, 0), 2)
    
    cv2.imwrite(os.path.join(output_dir, "eye_detection.jpg"), output)
    
    return count, end-start, acc


# ---------- 10. SMILE DETECTION ----------
def smile_detection_method(img):
    start = time.time()
    
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    smile_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_smile.xml'
    )
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.05, 3)
    
    # Count faces with smiles
    smiling_faces = []
    
    for (x,y,w,h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        smiles = smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.8, minNeighbors=20)
        
        # If we find a smile, count as detected
        if len(smiles) > 0:
            smiling_faces.append((x,y,w,h))
    
    output = img.copy()
    for (x,y,w,h) in smiling_faces:
        cv2.rectangle(output, (x,y), (x+w,y+h), (50, 200, 50), 2)
    
    count = len(smiling_faces)
    end = time.time()
    acc = min((count/actual_faces)*100, 100)
    
    cv2.putText(output, f"Smile: {count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (50, 200, 50), 2)
    
    cv2.imwrite(os.path.join(output_dir, "smile_detection.jpg"), output)
    
    return count, end-start, acc


# ---------- 11. YOLOV8 ----------
def yolov8_method(img):
    start = time.time()
    
    try:
        # Load YOLOv8 nano model (smallest, fastest)
        model = YOLO('yolov8n.pt')
        
        # Run detection
        results = model(img, conf=0.5, verbose=False)
        
        output = img.copy()
        count = 0
        
        # Extract detections
        if results and len(results) > 0:
            boxes = results[0].boxes
            
            for box in boxes:
                # Class 0 is "person" in COCO dataset
                if int(box.cls[0]) == 0:  
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    cv2.rectangle(output, (x1, y1), (x2, y2), (100, 150, 255), 2)
                    count += 1
        
        end = time.time()
        acc = min((count/actual_faces)*100, 100)
        
        cv2.putText(output, f"YOLOv8: {count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 150, 255), 2)
        
        cv2.imwrite(os.path.join(output_dir, "yolov8.jpg"), output)
        
        return count, end-start, acc
    except Exception as e:
        print(f"YOLOv8 error: {e}")
        return 0, 0, 0


# ---------- RUN ----------
print("Running face detection models...")
haar_c, haar_t, haar_a = haar_method(image)
dnn_c, dnn_t, dnn_a = dnn_method(image)
yu_c, yu_t, yu_a = yunet_method(image)
lbp_c, lbp_t, lbp_a = lbp_cascade_method(image)
haar_alt_c, haar_alt_t, haar_alt_a = haar_alt_method(image)
haar_alt_tree_c, haar_alt_tree_t, haar_alt_tree_a = haar_alt_tree_method(image)
profile_c, profile_t, profile_a = profile_faces_method(image)
eye_c, eye_t, eye_a = eye_detection_method(image)
smile_c, smile_t, smile_a = smile_detection_method(image)
yolo8_c, yolo8_t, yolo8_a = yolov8_method(image)

# ---------- RESULTS ----------
print("\n--- PERFORMANCE COMPARISON ---")
print(f"Haar       -> Faces: {haar_c}, Time: {haar_t:.4f}s, Accuracy: {haar_a:.2f}%")
print(f"Haar Alt   -> Faces: {haar_alt_c}, Time: {haar_alt_t:.4f}s, Accuracy: {haar_alt_a:.2f}%")
print(f"Haar Alt2  -> Faces: {haar_alt_tree_c}, Time: {haar_alt_tree_t:.4f}s, Accuracy: {haar_alt_tree_a:.2f}%")
print(f"Haar Alt3  -> Faces: {lbp_c}, Time: {lbp_t:.4f}s, Accuracy: {lbp_a:.2f}%")
print(f"Profile    -> Faces: {profile_c}, Time: {profile_t:.4f}s, Accuracy: {profile_a:.2f}%")
print(f"Eyes       -> Faces: {eye_c}, Time: {eye_t:.4f}s, Accuracy: {eye_a:.2f}%")
print(f"Smile      -> Faces: {smile_c}, Time: {smile_t:.4f}s, Accuracy: {smile_a:.2f}%")
print(f"DNN        -> Faces: {dnn_c}, Time: {dnn_t:.4f}s, Accuracy: {dnn_a:.2f}%")
print(f"YuNet      -> Faces: {yu_c}, Time: {yu_t:.4f}s, Accuracy: {yu_a:.2f}%")
print(f"YOLOv8     -> Faces: {yolo8_c}, Time: {yolo8_t:.4f}s, Accuracy: {yolo8_a:.2f}%")

print("\nOutput images saved in 'output' folder")