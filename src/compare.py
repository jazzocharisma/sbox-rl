"""Tabel perbandingan metrik S-box baru vs AES asli (halaman Pengujian S-box)."""

# (label, fungsi nilai dari dict evaluate(), arah, format)
#   arah "tinggi": makin tinggi makin baik; "rendah": makin rendah makin baik;
#   "dekat0.5": makin dekat ke 0,5 makin baik (diukur lewat |nilai - 0,5|)
SPEC = [
    ("NL (Nonlinearity)",              lambda m: m["NL"],                 "tinggi",   "{:.0f}", "maks. teoretis 8x8 = 120"),
    ("SAC rata-rata",                  lambda m: m["SAC"]["mean"],        "dekat0.5", "{:.4f}", "ideal 0,5"),
    ("SAC simpangan maks dari 0,5",    lambda m: m["SAC"]["max_dev"],     "rendah",   "{:.4f}", "ideal 0"),
    ("BIC-NL (minimum)",               lambda m: m["bic_nl_min"],         "tinggi",   "{:.0f}", "NL terendah dari semua pasangan bit output"),
    ("BIC-SAC rata-rata",              lambda m: m["bic_sac_mean"],       "dekat0.5", "{:.4f}", "ideal 0,5"),
    ("BIC-SAC simpangan maks dari 0,5", lambda m: m["bic_sac_max_dev"],   "rendah",   "{:.4f}", "ideal 0"),
    ("LAP (Linear Approx. Probability)", lambda m: m["LAP"],              "rendah",   "{:.4f}", "makin rendah makin baik"),
    ("DAP (Differential Approx. Probability)", lambda m: m["DAP"],        "rendah",   "{:.4f}", "makin rendah makin baik"),
]


def _verdict(arah, a, b):
    if arah == "tinggi":
        x, y = b, a
    elif arah == "rendah":
        x, y = -b, -a
    else:
        x, y = -abs(b - 0.5), -abs(a - 0.5)
    if abs(x - y) < 1e-12:
        return "Sama"
    return "Lebih baik dari AES" if x > y else "Lebih buruk dari AES"


def compare_rows(m_aes, m_new):
    """m_aes, m_new = keluaran metrics.evaluate(). Mengembalikan list dict siap ditampilkan."""
    rows = []
    for label, get, arah, fmt, ket in SPEC:
        a, b = get(m_aes), get(m_new)
        rows.append({
            "Metrik": label,
            "AES asli": fmt.format(a),
            "S-box baru": fmt.format(b),
            "Selisih (baru - AES)": ("{:+." + fmt.split(".")[1]).format(b - a),
            "Hasil": _verdict(arah, a, b),
            "Keterangan": ket,
        })
    return rows
