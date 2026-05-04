import cv2
import mediapipe as mp
import os
import time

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
image_path = r"E:\python\FaceDetection\LargeGroupphoto.jpg"
config = r"E:\python\FaceDetection\deploy.prototxt"
model = r"E:\python\FaceDetection\res10_300x300_ssd_iter_140000.caffemodel"
yunet_model = r"E:\python\FaceDetection\face_detection_yunet_2023mar.onnx"

# ---------- LOAD IMAGE ----------
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found")
    exit()

image = preprocess_image(image)

# ---------- OUTPUT ----------
os.makedirs("output", exist_ok=True)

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

    cv2.imwrite("output/haar.jpg", output)

    return count, end-start, acc


# ---------- 2. MEDIAPIPE ----------
def mediapipe_method(img):
    start = time.time()

    mp_face = mp.solutions.face_detection

    detector = mp_face.FaceDetection(
        model_selection=1,   # 0 = short range, 1 = long range (group images)
        min_detection_confidence=0.4
    )

    # 🔥 IMPORTANT: Resize DOWN (not up!)
    img_small = cv2.resize(img, (800, 600))

    rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)

    results = detector.process(rgb)

    output = img_small.copy()
    count = 0

    if results.detections:
        h, w, _ = output.shape

        for det in results.detections:
            bbox = det.location_data.relative_bounding_box

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            cv2.rectangle(output, (x,y), (x+bw,y+bh), (0,0,255), 2)
            count += 1

    end = time.time()

    acc = min((count / actual_faces) * 100, 100)

    cv2.putText(output, f"MediaPipe: {count}",
                (10,30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,0,255), 2)

    cv2.imwrite("output/mediapipe.jpg", output)

    return count, end-start, acc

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

    cv2.imwrite("output/dnn.jpg", output)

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

    cv2.imwrite("output/yunet.jpg", output)

    return count, end-start, acc


# ---------- RUN ----------
haar_c, haar_t, haar_a = haar_method(image)
mp_c, mp_t, mp_a = mediapipe_method(image)
dnn_c, dnn_t, dnn_a = dnn_method(image)
yu_c, yu_t, yu_a = yunet_method(image)

# ---------- RESULTS ----------
print("\n--- PERFORMANCE COMPARISON ---")
print(f"Haar       -> Faces: {haar_c}, Time: {haar_t:.4f}s, Accuracy: {haar_a:.2f}%")
print(f"MediaPipe  -> Faces: {mp_c}, Time: {mp_t:.4f}s, Accuracy: {mp_a:.2f}%")
print(f"DNN        -> Faces: {dnn_c}, Time: {dnn_t:.4f}s, Accuracy: {dnn_a:.2f}%")
print(f"YuNet      -> Faces: {yu_c}, Time: {yu_t:.4f}s, Accuracy: {yu_a:.2f}%")

print("\nOutput images saved in 'output' folder")