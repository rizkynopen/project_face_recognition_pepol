import os
import numpy as np
import matplotlib

matplotlib.use("Agg")  # simpan gambar tanpa membuka jendela
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

FILE_X, FILE_Y, FILE_NAMES = "features_X.npy", "labels_y.npy", "filenames.npy"
K_LIST = [1, 3, 5, 7, 9]
SPLITS = {"70:30": 0.3, "80:20": 0.2, "90:10": 0.1}
METRIC = "euclidean"
SEED = 42
OUT_DIR = "hasil"


def main():
    for f in (FILE_X, FILE_Y, FILE_NAMES):
        if not os.path.exists(f):
            print(f"[ERROR] {f} tidak ditemukan. Jalankan 02_ekstraksi_fitur.py dulu.")
            return
    os.makedirs(OUT_DIR, exist_ok=True)

    X, y, names = np.load(FILE_X), np.load(FILE_Y), np.load(FILE_NAMES)
    classes = np.unique(y)
    print(
        f"Total data: {len(X)} | Kelas: {[str(c) for c in classes]} | Dimensi fitur: {X.shape[1]}"
    )
    for c in classes:
        print(f"  - {c}: {(y == c).sum()} citra")

    # ---------- 1. Eksperimen split x K ----------
    print("\n=== AKURASI (%) SPLIT x K ===")
    header = "Split  | " + " | ".join(f"K={k}" for k in K_LIST)
    print(header)
    print("-" * len(header))

    table = {}
    best = {"acc": -1}
    for label, ts in SPLITS.items():
        Xtr, Xte, ytr, yte, _, nte = train_test_split(
            X, y, names, test_size=ts, random_state=SEED, stratify=y
        )
        row = []
        for k in K_LIST:
            knn = KNeighborsClassifier(n_neighbors=k, metric=METRIC).fit(Xtr, ytr)
            pred = knn.predict(Xte)
            acc = accuracy_score(yte, pred) * 100
            row.append(acc)
            if acc > best["acc"]:
                best = dict(acc=acc, split=label, k=k, yte=yte, pred=pred, nte=nte)
        table[label] = row
        print(f"{label:6s} | " + " | ".join(f"{a:5.1f}" for a in row))

    # ---------- 2. Cross validation ----------
    print("\n=== 5-FOLD STRATIFIED CROSS VALIDATION ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_mean, cv_std = [], []
    for k in K_LIST:
        scores = (
            cross_val_score(
                KNeighborsClassifier(n_neighbors=k, metric=METRIC), X, y, cv=skf
            )
            * 100
        )
        cv_mean.append(scores.mean())
        cv_std.append(scores.std())
        print(f"K={k}: {scores.mean():.2f}% (+/- {scores.std():.2f})")
    best_k_cv = K_LIST[int(np.argmax(cv_mean))]
    print(f"--> K terbaik berdasarkan CV: K={best_k_cv}")

    # ---------- 2b. Analisis kesalahan pada K terbaik (hasil CV), semua rasio ----------
    print(
        f"\n=== ANALISIS KESALAHAN PADA K={best_k_cv} (K TERBAIK CV), SEMUA RASIO ==="
    )
    for label, ts in SPLITS.items():
        Xtr, Xte, ytr, yte, _, nte = train_test_split(
            X, y, names, test_size=ts, random_state=SEED, stratify=y
        )
        pred = (
            KNeighborsClassifier(n_neighbors=best_k_cv, metric=METRIC)
            .fit(Xtr, ytr)
            .predict(Xte)
        )
        print(
            f"\n--- Rasio {label} | K={best_k_cv} | akurasi {accuracy_score(yte, pred) * 100:.2f}% ---"
        )
        print("Confusion matrix (baris = asli, kolom = prediksi):")
        print(confusion_matrix(yte, pred, labels=classes))
        print(classification_report(yte, pred, target_names=classes, zero_division=0))
        errs = [(n, t, p_) for n, t, p_ in zip(nte, yte, pred) if t != p_]
        if errs:
            print("File salah klasifikasi:")
            for n, t, p_ in errs:
                print(f"  - {n}: asli '{t}' -> prediksi '{p_}'")
        else:
            print("File salah klasifikasi: (tidak ada)")

    # ---------- 3. Detail konfigurasi terbaik (split) ----------
    print(
        f"\n=== KONFIGURASI TERBAIK PADA SPLIT: {best['split']}, K={best['k']} "
        f"(akurasi {best['acc']:.2f}%) ==="
    )
    print(
        classification_report(
            best["yte"], best["pred"], target_names=classes, zero_division=0
        )
    )

    print("File salah klasifikasi:")
    wrong = [
        (n, t, p) for n, t, p in zip(best["nte"], best["yte"], best["pred"]) if t != p
    ]
    if wrong:
        for n, t, p in wrong:
            print(f"  - {n}: asli '{t}' -> prediksi '{p}'")
    else:
        print("  (tidak ada)")

    # ---------- 4. Grafik ----------
    cm = confusion_matrix(best["yte"], best["pred"], labels=classes)
    fig, ax = plt.subplots(1, 3, figsize=(19, 5))

    # heatmap confusion matrix dengan matplotlib murni (tanpa seaborn/pandas)
    im = ax[0].imshow(cm, cmap="Blues")
    ax[0].set_xticks(range(len(classes)))
    ax[0].set_yticks(range(len(classes)))
    ax[0].set_xticklabels(classes)
    ax[0].set_yticklabels(classes)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax[0].text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=14,
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.04)
    ax[0].set_title(
        f"Confusion Matrix ({best['split']}, K={best['k']})\n"
        f"Akurasi: {best['acc']:.2f}%"
    )
    ax[0].set_xlabel("Prediksi")
    ax[0].set_ylabel("Label Asli")

    for label, row in table.items():
        ax[1].plot(K_LIST, row, marker="o", label=label)
    ax[1].set_title("Akurasi per Rasio Split vs Nilai K")
    ax[1].set_xlabel("K")
    ax[1].set_ylabel("Akurasi (%)")
    ax[1].set_xticks(K_LIST)
    ax[1].legend()
    ax[1].grid(alpha=0.3)

    ax[2].bar(
        [str(k) for k in K_LIST], cv_mean, yerr=cv_std, capsize=4, color="#87cefa"
    )
    ax[2].set_title("5-Fold Cross Validation")
    ax[2].set_xlabel("K")
    ax[2].set_ylabel("Akurasi rata-rata (%)")
    ax[2].set_ylim(0, 105)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "hasil_evaluasi.png")
    plt.savefig(out, dpi=150)
    print(f"\nGrafik tersimpan: {out}")


if __name__ == "__main__":
    main()
