"""Klasifikasi 6 tingkat kematangan pisang: HSV color masking + morfologi (tanpa ML)."""
import base64
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

# ============================ KONFIGURASI HSV ============================
# Skala OpenCV: H 0-179, S/V 0-255. h=None berarti Hue bebas.
# URUTAN LIST = URUTAN PRIORITAS (atas menang bila rentang tumpang tindih).
KELAS = [
    {"kunci": "busuk",         "nama": "Busuk",          "h": None,    "s": (0, 255),   "v": (0, 59),    "warna": "#c13584"},
    {"kunci": "terlalu_matang", "nama": "Terlalu matang", "h": (8, 19),  "s": (60, 255),  "v": (60, 200),  "warna": "#e5602b"},
    {"kunci": "matang",        "nama": "Matang",         "h": (20, 27), "s": (100, 255), "v": (140, 255), "warna": "#ffb000"},
    {"kunci": "setengah",      "nama": "Setengah matang", "h": (28, 34), "s": (80, 255),  "v": (100, 255), "warna": "#f2e94e"},
    {"kunci": "belum_matang",  "nama": "Belum matang",   "h": (35, 85), "s": (80, 255),  "v": (140, 255), "warna": "#8ed45a"},
    {"kunci": "baru_panen",    "nama": "Baru panen",     "h": (40, 85), "s": (80, 255),  "v": (40, 139),  "warna": "#1b8a3a"},
]
GELAP_V = 60                 # piksel dengan V di bawah ini tetap dianggap objek (pisang busuk)
KILAU_S, KILAU_V = 40, 235   # kilau: S rendah dan V sangat tinggi -> dikeluarkan
MIN_AREA_OBJEK = 0.01        # objek minimal 1% luas citra, jika kurang dianggap tidak terdeteksi
BATAS = {"ukuran": (200, 800, False, 400),   # (min, maks, harus_ganjil, default)
         "gauss": (1, 15, True, 5),
         "morf": (1, 15, True, 3),
         "sat_latar": (0, 120, False, 40)}
# =========================================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB


class InputError(Exception):
    pass


def hex_ke_bgr(h):
    return tuple(int(h[i:i + 2], 16) for i in (5, 3, 1))


def teks_rentang(k):
    h = "bebas" if k["h"] is None else f'{k["h"][0]}-{k["h"][1]}'
    return f'H {h}, S {k["s"][0]}-{k["s"][1]}, V {k["v"][0]}-{k["v"][1]}'


def baca_parameter(form):
    """Validasi parameter dari form: rentang dan kernel ganjil."""
    p = {}
    for nama, (lo, hi, ganjil, default) in BATAS.items():
        try:
            nilai = int(form.get(nama, default))
        except ValueError:
            raise InputError(f"Parameter '{nama}' harus berupa angka bulat.")
        if not lo <= nilai <= hi:
            raise InputError(f"Parameter '{nama}' harus antara {lo} dan {hi}.")
        if ganjil and nilai % 2 == 0:
            raise InputError(f"Kernel '{nama}' harus bernilai ganjil.")
        p[nama] = nilai
    return p


def baca_citra(file):
    """Pastikan format JPG/PNG dan citra bisa dibaca."""
    nama = (file.filename or "").lower()
    if not nama.endswith((".jpg", ".jpeg", ".png")):
        raise InputError("Format tidak didukung. Gunakan file JPG atau PNG.")
    data = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise InputError("File tidak dapat dibaca sebagai citra. Coba file lain.")
    return img


def preprocessing(img, ukuran, k_gauss):
    """Resize (sisi terpanjang = ukuran, rasio dijaga) lalu Gaussian Filter."""
    h, w = img.shape[:2]
    skala = ukuran / max(h, w)
    interp = cv2.INTER_AREA if skala < 1 else cv2.INTER_LINEAR
    kecil = cv2.resize(img, (max(1, round(w * skala)), max(1, round(h * skala))), interpolation=interp)
    halus = cv2.GaussianBlur(kecil, (k_gauss, k_gauss), 0) if k_gauss > 1 else kecil.copy()
    return kecil, halus


def morfologi(mask, k):
    """Opening (erosi->dilasi) lalu closing (dilasi->erosi)."""
    if k <= 1:
        return mask
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)


def mask_objek(hsv, sat_latar):
    """Pisahkan pisang dari latar polos: S rendah = latar, gelap tetap objek, kilau dibuang."""
    _, s, v = cv2.split(hsv)
    obj = ((s >= sat_latar) | (v < GELAP_V)) & ~((s < KILAU_S) & (v >= KILAU_V))
    return obj.astype(np.uint8) * 255


def buang_noise_komponen(mask):
    """Buang bercak kecil di luar objek utama (<5% komponen terbesar)."""
    n, lab, stat, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    luas = stat[1:, cv2.CC_STAT_AREA]
    simpan = [i + 1 for i, a in enumerate(luas) if a >= 0.05 * luas.max()]
    return (np.isin(lab, simpan) * 255).astype(np.uint8)


def mask_kelas(hsv, obj):
    """Satu mask per kelas dari rentang H, S, dan V; hanya di area pisang."""
    h, s, v = cv2.split(hsv)
    hasil = []
    for k in KELAS:
        m = (s >= k["s"][0]) & (s <= k["s"][1]) & (v >= k["v"][0]) & (v <= k["v"][1])
        if k["h"] is not None:
            m &= (h >= k["h"][0]) & (h <= k["h"][1])
        hasil.append((m & (obj > 0)).astype(np.uint8) * 255)
    return hasil


def klasifikasi_piksel(masks):
    """Resolusi tumpang tindih: urutan prioritas, satu piksel satu kelas (-1 = tak terklasifikasi)."""
    label = np.full(masks[0].shape, -1, np.int8)
    for i, m in enumerate(masks):
        label[(m > 0) & (label == -1)] = i
    return label


def render_label(label):
    """Gambar hasil masking: tiap kelas berwarna berbeda, latar hitam."""
    kanvas = np.zeros(label.shape + (3,), np.uint8)
    for i, k in enumerate(KELAS):
        kanvas[label == i] = hex_ke_bgr(k["warna"])
    return kanvas


def b64(img, fmt=".png"):
    params = [cv2.IMWRITE_JPEG_QUALITY, 88] if fmt == ".jpg" else []
    ok, buf = cv2.imencode(fmt, img, params)
    mime = "jpeg" if fmt == ".jpg" else "png"
    return f"data:image/{mime};base64," + base64.b64encode(buf).decode()


def analisis(img, p):
    kecil, halus = preprocessing(img, p["ukuran"], p["gauss"])
    hsv = cv2.cvtColor(halus, cv2.COLOR_BGR2HSV)
    obj = buang_noise_komponen(mask_objek(hsv, p["sat_latar"]))
    obj_m = morfologi(obj, p["morf"])
    total = int(np.count_nonzero(obj_m))
    if total < MIN_AREA_OBJEK * obj.size:
        raise InputError("Pisang tidak terdeteksi. Pastikan latar polos dan turunkan 'ambang saturasi latar'.")

    masks = mask_kelas(hsv, obj)
    label_sebelum = klasifikasi_piksel(masks)
    label_sebelum[obj_m == 0] = -1
    masks_m = [morfologi(m, p["morf"]) & obj_m for m in masks]
    label = klasifikasi_piksel(masks_m)

    piksel = [int(np.count_nonzero(label == i)) for i in range(len(KELAS))]
    persen = [round(x / total * 100, 2) for x in piksel]
    utama = int(np.argmax(persen))
    return {
        "status": KELAS[utama]["nama"], "warna_status": KELAS[utama]["warna"],
        "persen": [{"kunci": k["kunci"], "nama": k["nama"], "warna": k["warna"], "persen": persen[i], "piksel": piksel[i]}
                   for i, k in enumerate(KELAS)],
        "tak_terklasifikasi": round(100 - sum(persen), 2),
        "total_piksel": total,
        "gambar": {"asli": b64(kecil, ".jpg"), "gauss": b64(halus, ".jpg"),
                   "mask_sebelum": b64(render_label(label_sebelum)), "mask": b64(render_label(label))},
    }


@app.route("/")
def index():
    kelas = [dict(k, rentang=teks_rentang(k)) for k in KELAS]
    return render_template("index.html", kelas=kelas, batas=BATAS)


@app.route("/analisis", methods=["POST"])
def route_analisis():
    mulai = time.perf_counter()
    try:
        file = request.files.get("citra")
        if file is None:
            raise InputError("Tidak ada file yang diunggah.")
        p = baca_parameter(request.form)
        hasil = analisis(baca_citra(file), p)
    except InputError as e:
        return jsonify(error=str(e)), 400
    except cv2.error:
        return jsonify(error="Terjadi kesalahan saat memproses citra. Coba citra lain."), 500
    hasil["waktu_ms"] = round((time.perf_counter() - mulai) * 1000)
    return jsonify(hasil)


@app.errorhandler(413)
def terlalu_besar(_):
    return jsonify(error="File terlalu besar. Maksimal 10 MB."), 413


if __name__ == "__main__":
    app.run(debug=True)
