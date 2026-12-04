import os
import cv2
import numpy as np

INPUT_FOLDER = "dataset_processed"
LEVEL = 2
OUT_X, OUT_Y, OUT_NAMES = "features_X.npy", "labels_y.npy", "filenames.npy"


def haar_ll(image, level=LEVEL):
    a = image.astype(np.float32)
    for _ in range(level):
        a = (a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]) / 2.0
    return a


def extract_haar_features(image, level=LEVEL):
    return haar_ll(image, level).flatten()


def main():
    if not os.path.isdir(INPUT_FOLDER):
        print(
            f"[ERROR] Folder '{INPUT_FOLDER}' belum ada. Jalankan 01_preprocessing.py dulu."
        )
        return

    X, y, names = [], [], []
    print("--- MULAI EKSTRAKSI FITUR ---")
    for person in sorted(os.listdir(INPUT_FOLDER)):
        folder = os.path.join(INPUT_FOLDER, person)
        if not os.path.isdir(folder):
            continue
        count = 0
        for fname in sorted(os.listdir(folder)):
            img = cv2.imread(os.path.join(folder, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            X.append(extract_haar_features(img))
            y.append(person)
            names.append(fname)
            count += 1
        print(f"> {person}: {count} citra")

    if not X:
        print("[ERROR] Tidak ada data.")
        return

    X = np.array(X)
    np.save(OUT_X, X)
    np.save(OUT_Y, np.array(y))
    np.save(OUT_NAMES, np.array(names))
    print(f"\nTotal data   : {len(X)}")
    print(f"Dimensi fitur: {X.shape[1]} per citra")
    print(f"Tersimpan    : {OUT_X}, {OUT_Y}, {OUT_NAMES}")


if __name__ == "__main__":
    main()
