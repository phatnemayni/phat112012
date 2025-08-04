import cv2
import os
import numpy as np
import smtplib
import ssl
from email.message import EmailMessage

# --- Thông tin Gmail ---
EMAIL_SENDER = "phamducphatd@gmail.com"
EMAIL_RECEIVER = "phamducphatd@gmail.com"
EMAIL_PASSWORD = "xlzg rrxr legm uabt"  # App password Gmail

# --- Tên người dùng ---
USERNAME = "phat"

# --- Đường dẫn ---
FACE_DIR = f"faces/{USERNAME}"
MODEL_FILE = "face_model.yml"
LABEL_FILE = "label_map.txt"
HAAR_FILE = "haarcascade_frontalface_default.xml"

# --- Gửi ảnh qua email ---
def gui_anh_qua_email(filename="intruder.jpg"):
    print("📤 Gửi email cảnh báo...")
    msg = EmailMessage()
    msg["Subject"] = "🚨 Cảnh báo: Có người trước webcam!"
    msg["From"] = EMAIL_SENDER
    msg["To"] = EMAIL_RECEIVER
    msg.set_content("Phát hiện có người trước webcam. Xem ảnh đính kèm.")

    with open(filename, "rb") as f:
        msg.add_attachment(f.read(), maintype="image", subtype="jpeg", filename=filename)

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.send_message(msg)

    print("✅ Email đã gửi!")

# --- Thu thập ảnh khuôn mặt ---
def thu_thap_khuon_mat():
    os.makedirs(FACE_DIR, exist_ok=True)
    cam = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(HAAR_FILE)
    count = 0
    print("📸 Nhìn thẳng webcam để thu thập khuôn mặt...")

    while count < 50:
        ret, frame = cam.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            count += 1
            cv2.imwrite(f"{FACE_DIR}/{count}.jpg", face_img)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.imshow("Thu thập khuôn mặt", frame)
        if cv2.waitKey(1) == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()
    print("✅ Đã thu thập xong.")

# --- Huấn luyện mô hình ---
def huan_luyen_model():
    print("🧠 Huấn luyện mô hình nhận diện...")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, labels = [], []
    label_map = {}
    label = 0

    for person in os.listdir("faces"):
        path = os.path.join("faces", person)
        if not os.path.isdir(path): continue
        label_map[label] = person
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            faces.append(img)
            labels.append(label)
        label += 1

    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_FILE)
    with open(LABEL_FILE, "w") as f:
        for k, v in label_map.items():
            f.write(f"{k}:{v}\n")
    print("✅ Huấn luyện xong!")

# --- Nhận diện khuôn mặt ---
def nhan_dien_khuon_mat():
    print("🕵️ Nhận diện khuôn mặt...")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)
    face_cascade = cv2.CascadeClassifier(HAAR_FILE)

    label_map = {}
    with open(LABEL_FILE, "r") as f:
        for line in f:
            k, v = line.strip().split(":")
            label_map[int(k)] = v

    cam = cv2.VideoCapture(0)
    ret, frame = cam.read()
    if not ret:
        print("❌ Không truy cập được camera")
        return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    print(f"🔍 Phát hiện {len(faces)} khuôn mặt")

    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        label, confidence = recognizer.predict(face_roi)
        name = label_map.get(label, "unknown")
        print(f"🎭 Nhận diện: {name} - Độ tin cậy: {confidence:.2f}")

        if name != USERNAME or confidence > 60:
            filename = "intruder.jpg"
            cv2.imwrite(filename, frame)
            gui_anh_qua_email(filename)
        else:
            print("✅ Là bạn Phát, không gửi email.")

    cam.release()

# --- Chạy chương trình ---
if __name__ == "__main__":
    # Kiểm tra file Haar
    if not os.path.exists(HAAR_FILE):
        print(f"❌ Thiếu file {HAAR_FILE}")
        print("📥 Tải từ: https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml")
        exit()

    # Nếu chưa có dữ liệu khuôn mặt
    if not os.path.exists(FACE_DIR) or len(os.listdir(FACE_DIR)) < 10:
        thu_thap_khuon_mat()

    # Nếu chưa có mô hình
    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABEL_FILE):
        huan_luyen_model()

    # Bắt đầu nhận diện
    nhan_dien_khuon_mat()
