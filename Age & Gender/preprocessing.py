# prepare_dataset.py
import os, cv2, numpy as np
from mtcnn import MTCNN    # pip install mtcnn
from tqdm import tqdm

DATA_DIR = r"E:\DS Course\Age & Gender\UTKFace"    # folder with UTKFace files
OUT_FILE = "utk_96_clahe.npz"
IMG_SIZE = (96,96)

detector = MTCNN()
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

images, ages, genders = [], [], []

for fname in tqdm(os.listdir(DATA_DIR)):
    if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    try:
        age, gender, *_ = fname.split("_")
        age = int(age); gender = int(gender)
    except:
        continue

    path = os.path.join(DATA_DIR, fname)
    img = cv2.imread(path)
    if img is None:
        continue
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # detect face with MTCNN
    detections = detector.detect_faces(rgb)
    if len(detections) == 0:
        # fallback: center crop
        h,w = rgb.shape[:2]
        cx, cy = w//2, h//2
        s = min(h,w)//2
        face = rgb[cy-s:cy+s, cx-s:cx+s]
    else:
        x, y, w, h = detections[0]['box']
        x, y = max(0,x), max(0,y)
        face = rgb[y:y+h, x:x+w]

    try:
        face = cv2.resize(face, IMG_SIZE)
    except:
        continue

    # ==== Apply CLAHE per channel ====
    lab = cv2.cvtColor(face, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    face_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)

    images.append(face_clahe)
    ages.append(age)
    genders.append(gender)

X = np.asarray(images, dtype=np.float32) / 255.0
y_age = np.asarray(ages, dtype=np.float32)
y_gender = np.asarray(genders, dtype=np.int32)

np.savez_compressed(OUT_FILE, X=X, y_age=y_age, y_gender=y_gender)
print("Saved:", OUT_FILE, "Shapes:", X.shape, y_age.shape, y_gender.shape)
