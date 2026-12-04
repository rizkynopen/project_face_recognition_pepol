import os
import cv2

INPUT_FOLDER = "dataset"
OUTPUT_FOLDER = "dataset_processed"
IMG_SIZE = 196
MAX_DETECT_SIDE = 1280
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_and_shrink(path):
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = MAX_DETECT_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(
            img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    return img


def detect_largest_face(gray, cascade):
    # percobaan 1: parameter ketat; percobaan 2: lebih longgar jika gagal
    for min_neighbors in (5, 3):
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=min_neighbors, minSize=(60, 60)
        )
        if len(faces) > 0:
            return max(faces, key=lambda f: f[2] * f[3])
    return None


def main():
    if not os.path.isdir(INPUT_FOLDER):
        print(f"[ERROR] Folder '{INPUT_FOLDER}' tidak ditemukan.")
        return

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    total, saved, skipped = 0, 0, []
    print("--- MULAI PREPROCESSING ---")

    for person in sorted(os.listdir(INPUT_FOLDER)):
        in_dir = os.path.join(INPUT_FOLDER, person)
        if not os.path.isdir(in_dir):
            continue
        out_dir = os.path.join(OUTPUT_FOLDER, person)
        os.makedirs(out_dir, exist_ok=True)
        print(f"> Memproses: {person}")

        for fname in sorted(os.listdir(in_dir)):
            if not fname.lower().endswith(VALID_EXT):
                continue
            total += 1
            img = load_and_shrink(os.path.join(in_dir, fname))
            if img is None:
                skipped.append(f"{person}/{fname} (gagal dibaca)")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            face = detect_largest_face(gray, cascade)
            if face is None:
                skipped.append(f"{person}/{fname} (wajah tidak terdeteksi)")
                continue

            x, y, w, h = face
            roi = gray[y : y + h, x : x + w]
            roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            roi = cv2.equalizeHist(roi)

            # simpan sebagai .png agar tidak ada kompresi lossy tambahan
            out_name = os.path.splitext(fname)[0] + ".png"
            cv2.imwrite(os.path.join(out_dir, out_name), roi)
            saved += 1

    print("\n--- SELESAI ---")
    print(f"Total foto asli : {total}")
    print(f"Wajah disimpan  : {saved}")
    if skipped:
        print(f"Dilewati ({len(skipped)}):")
        for s in skipped:
            print("  -", s)
        print(
            "Tips: cek foto-foto di atas secara manual, ganti/ambil ulang bila perlu."
        )


if __name__ == "__main__":
    main()
