"""
PENGUJIAN DENGAN DATA BARU (foto yang TIDAK ada di dataset latih)

Model KNN dilatih dari seluruh data (features_X.npy + labels_y.npy), lalu dipakai untuk
menebak foto baru. Tahap pra-pemrosesan dan ekstraksi fitur dibuat SAMA PERSIS dengan
01_preprocessing.py dan 02_ekstraksi_fitur.py:
  perkecil (sisi maks 1280) -> grayscale -> Haar Cascade (minNeighbors 5, cadangan 3,
  minSize 60x60) -> ambil wajah terbesar -> crop -> resize 196x196 -> histogram
  equalization -> Haar Wavelet level 2 (LL) -> 2401 fitur -> KNN (Euclidean).

Cara pakai (di terminal, .venv aktif, di folder project):

  1) Foto baru TANPA label (hanya menebak):
       python 05_prediksi.py gambar foto1.jpg foto2.jpg
       python 05_prediksi.py folder uji_baru_tanpa_label

  2) Foto baru DENGAN label -> hitung akurasi (siapkan subfolder bernama kelas):
         uji_baru/
             Lindo/  foto1.jpg ...
             Rizky/  foto1.jpg ...
       python 05_prediksi.py evaluasi uji_baru

  3) Kamera laptop real-time (tekan Q untuk keluar):
       python 05_prediksi.py kamera

Hasil tersimpan di folder 'hasil_prediksi/' (gambar beranotasi, CSV, confusion matrix).
"""
import csv
import os
import sys

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

K_NEIGHBORS = 5          # K terbaik dari hasil CV (03_klasifikasi_knn.py)
IMG_SIZE = 196
LEVEL = 2
MAX_DETECT_SIDE = 1280
FILE_X, FILE_Y = "features_X.npy", "labels_y.npy"
OUT_DIR = "hasil_prediksi"
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ---------- pra-pemrosesan + ekstraksi fitur (sama dengan 01 dan 02) ----------
def haar_ll(image, level=LEVEL):
    a = image.astype(np.float32)
    for _ in range(level):
        a = (a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]) / 2.0
    return a


def load_and_shrink(path):
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    s = MAX_DETECT_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def detect_faces(gray, cascade, fallback=True):
    """Daftar wajah (x, y, w, h). minNeighbors=5, jika kosong dicoba 3 (seperti 01)."""
    tries = (5, 3) if fallback else (5,)
    for mn in tries:
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=mn, minSize=(60, 60))
        if len(faces) > 0:
            return [tuple(int(v) for v in f) for f in faces]
    return []


def face_to_feature(gray, box):
    x, y, w, h = box
    roi = gray[y:y + h, x:x + w]
    roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    roi = cv2.equalizeHist(roi)
    return haar_ll(roi).flatten().reshape(1, -1)


def predict_box(knn, gray, box):
    feat = face_to_feature(gray, box)
    label = str(knn.predict(feat)[0])
    conf = float(knn.predict_proba(feat).max() * 100)          # % tetangga yang sepakat
    dist, _ = knn.kneighbors(feat)
    return label, conf, float(dist.mean())                      # jarak rata-rata K tetangga


def load_model():
    if not (os.path.exists(FILE_X) and os.path.exists(FILE_Y)):
        print("[ERROR] features_X.npy / labels_y.npy belum ada. Jalankan 02_ekstraksi_fitur.py dulu.")
        sys.exit(1)
    X, y = np.load(FILE_X), np.load(FILE_Y)
    knn = KNeighborsClassifier(n_neighbors=K_NEIGHBORS, metric="euclidean").fit(X, y)
    print(f"Model siap: {len(X)} data latih, K={K_NEIGHBORS}, kelas={[str(c) for c in np.unique(y)]}")
    return knn


def largest(faces):
    return max(faces, key=lambda f: f[2] * f[3])


def draw(img, box, text):
    x, y, w, h = box
    t = max(2, img.shape[1] // 300)
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 0), t)
    cv2.putText(img, text, (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.7, img.shape[1] / 1200), (0, 200, 0), t)


# ---------- mode: gambar / folder (tanpa label) ----------
def run_images(paths, knn, cascade):
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for p in paths:
        img = load_and_shrink(p)
        if img is None:
            print(f"[SKIP] gagal dibaca: {p}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, cascade)
        name = os.path.basename(p)
        if not faces:
            print(f"{name}: wajah tidak terdeteksi")
            rows.append([name, "TIDAK TERDETEKSI", "", ""])
            continue
        box = largest(faces)
        label, conf, dist = predict_box(knn, gray, box)
        print(f"{name}: prediksi = {label} (suara {conf:.0f}%, jarak rata-rata {dist:.0f})")
        rows.append([name, label, f"{conf:.0f}", f"{dist:.1f}"])
        draw(img, box, f"{label} ({conf:.0f}%)")
        cv2.imwrite(os.path.join(OUT_DIR, "pred_" + os.path.splitext(name)[0] + ".png"), img)
    out = os.path.join(OUT_DIR, "prediksi.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "prediksi", "suara_persen", "jarak_rata2"])
        w.writerows(rows)
    print(f"\nTersimpan di '{OUT_DIR}/': prediksi.csv dan gambar pred_*.png")


# ---------- mode: evaluasi (dengan label) ----------
def run_evaluation(folder, knn, cascade, known):
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, y_true, y_pred = [], [], []
    undetected = []
    for cls in sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))):
        if cls not in known:
            print(f"[LEWAT] subfolder '{cls}' bukan kelas model {known}. Samakan nama folder.")
            continue
        files = sorted(f for f in os.listdir(os.path.join(folder, cls)) if f.lower().endswith(VALID_EXT))
        print(f"> {cls}: {len(files)} foto baru")
        for fn in files:
            img = load_and_shrink(os.path.join(folder, cls, fn))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(gray, cascade)
            if not faces:
                undetected.append(f"{cls}/{fn}")
                rows.append([cls, fn, "TIDAK TERDETEKSI", "", "", ""])
                continue
            box = largest(faces)
            label, conf, dist = predict_box(knn, gray, box)
            ok = "Benar" if label == cls else "Salah"
            y_true.append(cls)
            y_pred.append(label)
            rows.append([cls, fn, label, ok, f"{conf:.0f}", f"{dist:.1f}"])
            draw(img, box, f"{label} ({conf:.0f}%) {ok}")
            cv2.imwrite(os.path.join(OUT_DIR, f"eval_{cls}_{os.path.splitext(fn)[0]}.png"), img)

    with open(os.path.join(OUT_DIR, "evaluasi_uji_baru.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label_asli", "file", "prediksi", "status", "suara_persen", "jarak_rata2"])
        w.writerows(rows)

    if not y_true:
        print("Tidak ada foto yang bisa dievaluasi.")
        return
    classes = list(known)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    print("\n=== HASIL PENGUJIAN DATA BARU ===")
    print(f"Foto dievaluasi : {len(y_true)}   (wajah tidak terdeteksi: {len(undetected)})")
    print(f"Akurasi         : {accuracy_score(y_true, y_pred) * 100:.2f}%  "
          f"({int((np.array(y_true) == np.array(y_pred)).sum())} benar dari {len(y_true)})")
    print("\nConfusion matrix (baris = asli, kolom = prediksi):")
    print("            " + "  ".join(f"{c:>8s}" for c in classes))
    for c, row in zip(classes, cm):
        print(f"{c:>10s}  " + "  ".join(f"{v:8d}" for v in row))
    print()
    print(classification_report(y_true, y_pred, labels=classes, zero_division=0))
    wrong = [r for r in rows if len(r) == 6 and r[3] == "Salah"]
    print("Foto yang salah:" if wrong else "Tidak ada foto yang salah.")
    for r in wrong:
        print(f"  - {r[0]}/{r[1]}: asli '{r[0]}' -> prediksi '{r[2]}' (suara {r[4]}%)")
    if undetected:
        print("Wajah tidak terdeteksi (tidak dihitung): " + ", ".join(undetected))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4.5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes); ax.set_yticklabels(classes)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_title(f"Confusion Matrix Data Baru (K={K_NEIGHBORS})\nAkurasi {accuracy_score(y_true, y_pred) * 100:.2f}%")
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Label Asli")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "confusion_matrix_uji_baru.png"), dpi=150)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print("(gambar confusion matrix dilewati:", e, ")")
    print(f"\nTersimpan di '{OUT_DIR}/': evaluasi_uji_baru.csv, confusion_matrix_uji_baru.png, eval_*.png")


# ---------- mode: kamera ----------
def run_camera(knn, cascade):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak bisa dibuka. Tutup aplikasi lain yang memakai kamera, atau coba VideoCapture(1).")
        return
    print("Kamera aktif. Tekan Q pada jendela kamera untuk keluar.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for box in detect_faces(gray, cascade, fallback=False):
            label, conf, _ = predict_box(knn, gray, box)
            draw(frame, box, f"{label} ({conf:.0f}%)")
        cv2.imshow("Pengenalan Wajah (Q = keluar)", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    mode, args = sys.argv[1].lower(), sys.argv[2:]
    knn = load_model()
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    known = [str(c) for c in knn.classes_]

    if mode == "gambar" and args:
        run_images(args, knn, cascade)
    elif mode == "folder" and args and os.path.isdir(args[0]):
        paths = [os.path.join(args[0], f) for f in sorted(os.listdir(args[0])) if f.lower().endswith(VALID_EXT)]
        run_images(paths, knn, cascade)
    elif mode == "evaluasi" and args and os.path.isdir(args[0]):
        run_evaluation(args[0], knn, cascade, known)
    elif mode == "kamera":
        run_camera(knn, cascade)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
