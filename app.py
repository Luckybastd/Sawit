import html
import json
import math
import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

TAHUN_REFERENSI = 2027
BATAS_UMUR_MUDA_DEFAULT = 6.0

st.set_page_config(
    page_title="NutriPalm Smart",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0f3d2e 0%, #1b5e3f 60%, #2d7a4f 100%);
        color: #f4faf6;
        padding: 2.2rem 2.4rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 28px rgba(15, 61, 46, 0.18);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        color: #e2f5e9;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
        letter-spacing: 0.03em;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 0.5rem 0;
        line-height: 1.2;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        color: #dcefe3;
        margin: 0;
        line-height: 1.6;
        max-width: 780px;
    }
    .status-banner {
        background: #ecfdf3;
        border-left: 6px solid #15803d;
        padding: 1.15rem 1.4rem;
        border-radius: 10px;
        margin: 0.8rem 0 1.1rem 0;
    }
    .status-label {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #166534;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .status-value {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0f3d2e;
        margin: 0;
    }
    .status-meta {
        font-size: 0.9rem;
        color: #3f624d;
        margin-top: 0.35rem;
        line-height: 1.5;
    }
    .info-chip {
        display: inline-block;
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        color: #166534;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

RESERVED_BLOCK_KEYS = {
    "jenis tanah",
    "tahun tanam",
    "umur tanaman",
    "is_young",
    "luas",
    "jumlah pokok",
    "sph",
    "history yield",
    "target yield",
}


# =============================================================================
# UTILITAS NORMALISASI & PEMBULATAN EXACT EXCEL
# =============================================================================
def _norm_key(name):
    return " ".join(str(name).strip().lower().split())


def _find_value(data_dict, aliases):
    """Mencari nilai berdasarkan pencocokan nama kolom exact (hindari bentrok N vs Zn)."""
    normalized = {_norm_key(k): v for k, v in data_dict.items()}
    for alias in aliases:
        target = _norm_key(alias)
        if target in normalized:
            val = normalized[target]
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return np.nan
            return val
    return np.nan


def excel_round(val, digits=0):
    factor = 10 ** digits
    x = float(val) * factor
    if x >= 0:
        return math.floor(x + 0.5) / factor
    return math.ceil(x - 0.5) / factor


def round_quarter(val):
    return excel_round(float(val) * 4.0, 0) / 4.0


# =============================================================================
# KATEGORI HARA & REKOMENDASI DOSIS (EXACT SHEET DATA KOLOM X:BB)
# =============================================================================
def kategori_daun(unsur, val, umur, batas_umur_muda=BATAS_UMUR_MUDA_DEFAULT):
    """Replikasi rumus Excel sheet Data kolom X:AE."""
    if val is None or pd.isna(val):
        return "Kosong"
    v = float(val)
    # Selaras evaluasi Excel: sel umur kosong (<6) bernilai TRUE (muda)
    muda = True if (umur is None or pd.isna(umur)) else (float(umur) < float(batas_umur_muda))

    if unsur == "N":
        if muda:
            return "Defisiensi" if v < 2.5 else "Rendah" if v < 2.6 else "Optimum" if v <= 2.9 else "Tinggi" if v <= 3.1 else "Excess"
        return "Defisiensi" if v < 2.3 else "Rendah" if v < 2.4 else "Optimum" if v <= 2.8 else "Tinggi" if v <= 3.1 else "Excess"
    if unsur == "P":
        if muda:
            return "Defisiensi" if v < 0.15 else "Rendah" if v < 0.16 else "Optimum" if v <= 0.19 else "Tinggi" if v <= 0.25 else "Excess"
        return "Defisiensi" if v < 0.14 else "Rendah" if v < 0.15 else "Optimum" if v <= 0.18 else "Tinggi" if v <= 0.25 else "Excess"
    if unsur == "K":
        if muda:
            return "Defisiensi" if v < 1.0 else "Rendah" if v < 1.1 else "Optimum" if v <= 1.3 else "Tinggi" if v <= 1.8 else "Excess"
        return "Defisiensi" if v < 0.75 else "Rendah" if v < 0.9 else "Optimum" if v <= 1.3 else "Tinggi" if v <= 1.6 else "Excess"
    if unsur == "Mg":
        if muda:
            return "Defisiensi" if v < 0.2 else "Rendah" if v < 0.3 else "Optimum" if v <= 0.45 else "Tinggi" if v <= 0.7 else "Excess"
        return "Defisiensi" if v < 0.2 else "Rendah" if v < 0.25 else "Optimum" if v <= 0.35 else "Tinggi" if v <= 0.7 else "Excess"
    if unsur == "Ca":
        if muda:
            # Exact Data!AB: tidak memiliki cabang "Excess" untuk tanaman muda
            return "Defisiensi" if v < 0.3 else "Rendah" if v < 0.5 else "Optimum" if v <= 0.7 else "Tinggi"
        return "Defisiensi" if v < 0.25 else "Rendah" if v < 0.5 else "Optimum" if v <= 0.75 else "Tinggi" if v <= 1.0 else "Excess"
    if unsur == "B":
        return "Defisiensi" if v < 8.0 else "Rendah" if v < 15.0 else "Optimum" if v <= 25.0 else "Tinggi" if v <= 40.0 else "Excess"
    if unsur == "Cu":
        return "Defisiensi" if v < 3.0 else "Rendah" if v < 5.0 else "Optimum" if v <= 7.0 else "Tinggi" if v <= 15.0 else "Excess"
    if unsur == "Zn":
        return "Defisiensi" if v < 10.0 else "Rendah" if v < 11.0 else "Optimum" if v <= 18.0 else "Tinggi" if v <= 80.0 else "Excess"
    return "Kosong"


def kategori_tanah(unsur, val):
    """Replikasi rumus Excel sheet Data kolom AF:AJ."""
    if val is None or pd.isna(val):
        return "Kosong"
    v = float(val)
    if unsur == "N":
        return "Sangat Rendah" if v < 0.1 else "Rendah" if v < 0.21 else "Sedang" if v <= 0.5 else "Tinggi" if v <= 0.75 else "Sangat Tinggi"
    if unsur == "P":
        return "Sangat Rendah" if v < 10.0 else "Rendah" if v <= 15.0 else "Sedang" if v <= 25.0 else "Tinggi" if v <= 35.0 else "Sangat Tinggi"
    if unsur == "K":
        return "Sangat Rendah" if v < 0.1 else "Rendah" if v <= 0.3 else "Sedang" if v <= 0.5 else "Tinggi" if v <= 1.0 else "Sangat Tinggi"
    if unsur == "Mg":
        return "Sangat Rendah" if v < 0.3 else "Rendah" if v < 1.1 else "Sedang" if v <= 2.0 else "Tinggi" if v <= 8.0 else "Sangat Tinggi"
    if unsur == "Ca":
        return "Sangat Rendah" if v < 2.0 else "Rendah" if v < 6.0 else "Sedang" if v <= 10.0 else "Tinggi" if v <= 20.0 else "Sangat Tinggi"
    return "Kosong"


def lengkapi_fitur_blok(data_blok, tahun_ref=TAHUN_REFERENSI, batas_umur_muda=BATAS_UMUR_MUDA_DEFAULT):
    row = dict(data_blok)

    umur = row.get("Umur Tanaman", np.nan)
    tahun_tanam = row.get("Tahun Tanam", np.nan)
    if (umur is None or pd.isna(umur)) and tahun_tanam is not None and pd.notna(tahun_tanam):
        row["Umur Tanaman"] = float(tahun_ref) - float(tahun_tanam)

    umur_final = row.get("Umur Tanaman", np.nan)
    row["Is_Young"] = (
        1 if (umur_final is None or pd.isna(umur_final) or float(umur_final) < float(batas_umur_muda)) else 0
    )

    luas = row.get("Luas", np.nan)
    jml_pokok = row.get("Jumlah Pokok", np.nan)
    if (
        luas is not None
        and pd.notna(luas)
        and float(luas) > 0
        and jml_pokok is not None
        and pd.notna(jml_pokok)
    ):
        row["SPH"] = float(jml_pokok) / float(luas)
    else:
        row["SPH"] = np.nan

    history_yield = row.get("History Yield", np.nan)
    if history_yield is not None and pd.notna(history_yield):
        row["Target Yield"] = float(history_yield) * 1.10
    else:
        row["Target Yield"] = np.nan

    return row


def hitung_kesimpulan_dan_dosis_excel(
    data_blok,
    tahun_ref=TAHUN_REFERENSI,
    batas_umur_muda=BATAS_UMUR_MUDA_DEFAULT,
):
    """Menghitung ulang seluruh kolom rumus Excel X:BB (kategori, kesimpulan AK, dan 10 pupuk)."""
    row = lengkapi_fitur_blok(data_blok, tahun_ref=tahun_ref, batas_umur_muda=batas_umur_muda)
    umur = row.get("Umur Tanaman", np.nan)
    tahun_tanam = row.get("Tahun Tanam", np.nan)
    luas = max(0.0, float(row.get("Luas", 0.0) or 0.0))
    pokok = max(0.0, float(row.get("Jumlah Pokok", 0.0) or 0.0))
    sph = (pokok / luas) if luas > 0 else 0.0
    hist_yield = max(0.0, float(row.get("History Yield", 0.0) or 0.0))
    hist_produksi = hist_yield * luas
    target_yield = hist_yield * 1.10
    target_produksi = target_yield * luas

    daun_vals = {
        "N": _find_value(row, ["N Daun", "N Daun (%)"]),
        "P": _find_value(row, ["P Daun", "P Daun (%)"]),
        "K": _find_value(row, ["K Daun", "K Daun (%)"]),
        "Mg": _find_value(row, ["Mg Daun", "Mg Daun (%)"]),
        "Ca": _find_value(row, ["Ca Daun", "Ca Daun (%)"]),
        "B": _find_value(row, ["B Daun", "B Daun (mg/kg atau ppm)"]),
        "Cu": _find_value(row, ["Cu Daun", "Cu Daun (mg/kg atau ppm)"]),
        "Zn": _find_value(row, ["Zn Daun", "Zn Daun (mg/kg atau ppm)"]),
    }
    tanah_vals = {
        "N": _find_value(row, ["N Tanah", "N Tanah (%)"]),
        "P": _find_value(row, ["P Tanah Tersedia", "P Tanah Tersedia (mg/kg)", "P Tanah"]),
        "K": _find_value(row, ["K Tanah", "K Tanah (cmolc/kg)"]),
        "Mg": _find_value(row, ["Mg Tanah", "Mg Tanah (cmolc/kg)"]),
        "Ca": _find_value(row, ["Ca Tanah", "Ca Tanah (cmolc/kg)"]),
    }

    kd = {u: kategori_daun(u, v, umur, batas_umur_muda=batas_umur_muda) for u, v in daun_vals.items()}
    kt = {u: kategori_tanah(u, v) for u, v in tanah_vals.items()}

    # Exact rumus Data!AK (tanpa Cu & Zn daun, tanpa Mg & Ca tanah)
    kurang = []
    for u in ["N", "P", "K", "Mg", "Ca", "B"]:
        if kd[u] in ("Defisiensi", "Rendah"):
            kurang.append(f"{u} pada Tanaman")
    for u in ["N", "P", "K"]:
        if kt[u] in ("Sangat Rendah", "Rendah"):
            kurang.append(f"{u} pada tanah")
    kesimpulan_ak = f"Kurang hara: {', '.join(kurang)}" if kurang else "Hara tersedia"

    # Skema 1: Pupuk Tunggal (Data!AQ:AW) — kg/pokok/tahun
    ap = target_yield
    urea = min(
        4.0,
        max(
            1.0,
            round_quarter(
                0.978
                + 0.0503 * ap
                + (0.25 if kd["N"] == "Defisiensi" else 0.125 if kd["N"] == "Rendah" else 0.0)
            ),
        ),
    )
    rock_phospat = min(
        3.0,
        max(
            1.0,
            round_quarter(
                1.008
                + 0.0307 * ap
                + (0.25 if kd["P"] == "Defisiensi" else 0.125 if kd["P"] == "Rendah" else 0.0)
                + (
                    0.25
                    if kt["P"] == "Sangat Rendah"
                    else 0.125
                    if kt["P"] == "Rendah"
                    else -0.25
                    if kt["P"] == "Sangat Tinggi"
                    else 0.0
                )
            ),
        ),
    )
    mop = min(
        5.75,
        max(
            2.0,
            round_quarter(
                2.091
                + 0.0608 * ap
                + (0.5 if kd["K"] == "Defisiensi" else 0.25 if kd["K"] == "Rendah" else 0.0)
                + (
                    0.5
                    if kt["K"] == "Sangat Rendah"
                    else 0.25
                    if kt["K"] == "Rendah"
                    else -0.25
                    if kt["K"] == "Tinggi"
                    else 0.0
                )
            ),
        ),
    )
    kieserite = min(
        2.5,
        max(
            0.75,
            round_quarter(
                0.613
                + 0.03314 * ap
                + (0.5 if kd["Mg"] == "Defisiensi" else 0.25 if kd["Mg"] == "Rendah" else 0.0)
                + (0.5 if kt["Mg"] == "Sangat Rendah" else 0.25 if kt["Mg"] == "Rendah" else 0.0)
            ),
        ),
    )
    borate_t = 0.10 if (tahun_tanam is not None and pd.notna(tahun_tanam)) else 0.0
    cu_t = 0.05 if kd["Cu"] in ("Rendah", "Defisiensi") else 0.0
    total_tunggal = round(urea + rock_phospat + mop + kieserite + borate_t + cu_t, 4)

    # Skema 2: Pupuk Majemuk + Tunggal (Data!AX:BB) — kg/pokok/tahun
    npk = min(
        9.0,
        max(
            5.5,
            round_quarter(
                5.8
                + 0.12 * ap
                + (0.25 if kd["P"] == "Defisiensi" else 0.0)
                + (0.5 if kd["K"] == "Defisiensi" else 0.0)
                + (0.25 if kd["Mg"] == "Defisiensi" else 0.0)
            ),
        ),
    )
    borate_m = 0.10 if (tahun_tanam is not None and pd.notna(tahun_tanam)) else 0.0
    dolomite = min(
        3.5,
        max(
            1.0,
            round_quarter(
                0.836
                + 0.0445 * ap
                + (0.25 if kt["Mg"] == "Sangat Rendah" else 0.125 if kt["Mg"] == "Rendah" else 0.0)
                + (0.25 if kt["Ca"] == "Sangat Rendah" else 0.125 if kt["Ca"] == "Rendah" else 0.0)
            ),
        ),
    )
    cu_m = 0.05 if kd["Cu"] in ("Rendah", "Defisiensi") else 0.0
    total_majemuk = round(npk + borate_m + dolomite + cu_m, 4)

    tunggal_items = [
        ("Urea", urea, "AQ"),
        ("RockPhospat", rock_phospat, "AR"),
        ("MOP", mop, "AS"),
        ("Kieserite", kieserite, "AT"),
        ("Borate", borate_t, "AU"),
        ("Cu", cu_t, "AV"),
    ]
    majemuk_items = [
        ("NPK 13:6:27:4", npk, "AX"),
        ("Borate", borate_m, "AY"),
        ("Dolomite", dolomite, "AZ"),
        ("Cu", cu_m, "BA"),
    ]

    def _build_df(items, total_kg_pokok, total_col):
        rows = []
        for nama, d_pokok, kol in items:
            rows.append(
                {
                    "Kolom Excel": kol,
                    "Jenis Pupuk": nama,
                    "Dosis (kg/pokok/thn)": round(d_pokok, 2),
                    "Dosis (kg/Ha/thn)": round(d_pokok * sph, 2),
                    "Total Blok (kg/thn)": round(d_pokok * pokok, 2),
                }
            )
        rows.append(
            {
                "Kolom Excel": total_col,
                "Jenis Pupuk": "TOTAL",
                "Dosis (kg/pokok/thn)": round(total_kg_pokok, 2),
                "Dosis (kg/Ha/thn)": round(total_kg_pokok * sph, 2),
                "Total Blok (kg/thn)": round(total_kg_pokok * pokok, 2),
            }
        )
        return pd.DataFrame(rows)

    kategori_rows = []
    for u, kol in [("N", "X"), ("P", "Y"), ("K", "Z"), ("Mg", "AA"), ("Ca", "AB"), ("B", "AC"), ("Cu", "AD"), ("Zn", "AE")]:
        v = daun_vals[u]
        kategori_rows.append(
            {
                "Kolom Excel": kol,
                "Kelompok": "Daun",
                "Unsur": f"{u} Daun",
                "Nilai Input": "-" if pd.isna(v) else round(float(v), 4),
                "Kategori Status": kd[u],
            }
        )
    for u, kol in [("N", "AF"), ("P", "AG"), ("K", "AH"), ("Mg", "AI"), ("Ca", "AJ")]:
        v = tanah_vals[u]
        kategori_rows.append(
            {
                "Kolom Excel": kol,
                "Kelompok": "Tanah",
                "Unsur": f"{u} Tanah",
                "Nilai Input": "-" if pd.isna(v) else round(float(v), 4),
                "Kategori Status": kt[u],
            }
        )

    return {
        "umur": umur,
        "is_young": bool(row["Is_Young"]),
        "sph": sph,
        "hist_produksi": hist_produksi,
        "target_yield": target_yield,
        "target_produksi": target_produksi,
        "kat_daun": kd,
        "kat_tanah": kt,
        "tabel_kategori": pd.DataFrame(kategori_rows),
        "kesimpulan_ak": kesimpulan_ak,
        "tunggal": {k: v for k, v, _ in tunggal_items},
        "total_tunggal": total_tunggal,
        "tabel_tunggal": _build_df(tunggal_items, total_tunggal, "AW"),
        "majemuk": {k: v for k, v, _ in majemuk_items},
        "total_majemuk": total_majemuk,
        "tabel_majemuk": _build_df(majemuk_items, total_majemuk, "BB"),
    }


# =============================================================================
# PEMUATAN ARTEFAK & INFERENSI (MULTI-LABEL & LEGACY SINGLE-LABEL)
# =============================================================================
def _pick_key(mapping, candidates):
    if not isinstance(mapping, dict):
        return None
    for cand in candidates:
        if cand in mapping and mapping[cand] not in (None, "", [], {}):
            return mapping[cand]
    lower_map = {str(k).strip().lower(): v for k, v in mapping.items()}
    for cand in candidates:
        val = lower_map.get(cand.lower())
        if val not in (None, "", [], {}):
            return val
    return None


def _resolve_artifact_path(artifact_dir, raw_path):
    if not raw_path:
        return None
    normalized = str(raw_path).strip().replace("\\", "/")
    candidates = [
        normalized if os.path.isabs(normalized) else os.path.join(artifact_dir, normalized),
        os.path.join(artifact_dir, os.path.basename(normalized)),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    target_name = os.path.basename(normalized).lower()
    if os.path.isdir(artifact_dir):
        for fname in os.listdir(artifact_dir):
            if fname.lower() == target_name:
                full = os.path.join(artifact_dir, fname)
                if os.path.isfile(full):
                    return full
    return candidates[0]


def _auto_find_file(artifact_dir, jenis_key, all_jenis_keys, pattern, allowed_exts=(".joblib", ".pkl", ".sav")):
    if not os.path.isdir(artifact_dir):
        return None
    target_soil = jenis_key.lower()
    other_soils = [j.lower() for j in all_jenis_keys if j.lower() != target_soil]
    exact_soil_matches = []
    shared_matches = []
    for fname in sorted(os.listdir(artifact_dir)):
        fpath = os.path.join(artifact_dir, fname)
        if not os.path.isfile(fpath):
            continue
        low = fname.lower()
        if not low.endswith(allowed_exts):
            continue
        if not re.search(pattern, low):
            continue
        if target_soil in low:
            exact_soil_matches.append(fpath)
        elif not any(other in low for other in other_soils):
            shared_matches.append(fpath)
    if len(exact_soil_matches) == 1:
        return exact_soil_matches[0]
    if not exact_soil_matches and len(shared_matches) == 1:
        return shared_matches[0]
    return None


def _parse_atomic_labels(raw_labels):
    if not isinstance(raw_labels, list) or not raw_labels:
        return []
    parsed = []
    for item in raw_labels:
        if isinstance(item, dict):
            name = _pick_key(item, ("label", "name", "display_name", "target"))
            parsed.append(" ".join(str(name if name is not None else item).split()))
        else:
            parsed.append(" ".join(str(item).split()))
    return parsed


def _format_atomic_label(raw_label):
    txt = " ".join(str(raw_label).split())
    if "pada" in txt.lower():
        return txt
    norm = re.sub(r"[_\-]+", " ", txt).strip().lower()
    norm = " ".join(norm.split())
    mapping = {
        "n daun": "N pada Tanaman",
        "p daun": "P pada Tanaman",
        "k daun": "K pada Tanaman",
        "mg daun": "Mg pada Tanaman",
        "ca daun": "Ca pada Tanaman",
        "b daun": "B pada Tanaman",
        "cu daun": "Cu pada Tanaman",
        "zn daun": "Zn pada Tanaman",
        "n tanah": "N pada tanah",
        "p tanah": "P pada tanah",
        "p tanah tersedia": "P pada tanah",
        "k tanah": "K pada tanah",
        "mg tanah": "Mg pada tanah",
        "ca tanah": "Ca pada tanah",
    }
    if norm in mapping:
        return mapping[norm]
    m_tanaman = re.match(r"^(n|p|k|mg|ca|b|cu|zn)\s+tanaman$", norm)
    if m_tanaman:
        return f"{m_tanaman.group(1).capitalize()} pada Tanaman"
    return txt


def _format_multilabel_summary(pred_bits, atomic_labels):
    kurang = [
        _format_atomic_label(lbl)
        for bit, lbl in zip(pred_bits, atomic_labels)
        if int(bit) == 1
    ]
    return f"Kurang hara: {', '.join(kurang)}" if kurang else "Hara tersedia"


def _label_set_from_summary(text):
    norm = _norm_key(text)
    if not norm or norm == "hara tersedia":
        return set()
    if norm.startswith("kurang hara:"):
        norm = norm[len("kurang hara:"):].strip()
    return {t.strip() for t in norm.split(",") if t.strip()}


class _ConstantBinaryEstimator:
    """Wrapper aman jika suatu label atomik bersifat konstan (hanya 1 kelas)."""

    def __init__(self, constant_val):
        self.constant_val = int(constant_val)
        self.classes_ = np.array([self.constant_val])

    def predict(self, X):
        return np.full(len(X), self.constant_val, dtype=int)

    def predict_proba(self, X):
        p1 = 1.0 if self.constant_val == 1 else 0.0
        return np.tile(np.array([[1.0 - p1, p1]]), (len(X), 1))


def _load_single_estimator(artifact_dir, item, nama_model=""):
    if item is None:
        return _ConstantBinaryEstimator(0), None
    if isinstance(item, dict):
        const_val = None
        for k in ("constant", "constant_class", "constant_value", "only_class"):
            if k in item and item[k] is not None:
                const_val = int(item[k])
                break
        file_ref = _pick_key(item, ("file", "model_file", "path", "filename"))
        if file_ref:
            path = _resolve_artifact_path(artifact_dir, file_ref)
            if path and os.path.isfile(path):
                if "xgb" in str(nama_model).lower() or path.lower().endswith((".json", ".ubj")):
                    m = xgb.XGBClassifier()
                    m.load_model(path)
                    return m, os.path.basename(path)
                return joblib.load(path), os.path.basename(path)
        if const_val is not None:
            return _ConstantBinaryEstimator(const_val), f"konstan({const_val})"
        raise FileNotFoundError(f"File model tidak ditemukan dari entri: {item!r}")

    path = _resolve_artifact_path(artifact_dir, item)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"File model tidak ditemukan: {item!r}")
    if "xgb" in str(nama_model).lower() or path.lower().endswith((".json", ".ubj")):
        m = xgb.XGBClassifier()
        m.load_model(path)
        return m, os.path.basename(path)
    return joblib.load(path), os.path.basename(path)


def _order_dict_model_entries(mapping, atomic_labels):
    if not mapping:
        return []
    keys = list(mapping.keys())
    if all(str(k).strip().isdigit() for k in keys):
        return [mapping[k] for k in sorted(keys, key=lambda x: int(str(x).strip()))]
    if atomic_labels:
        norm_map = {_norm_key(k): v for k, v in mapping.items()}
        norm_fmt_map = {_norm_key(_format_atomic_label(k)): v for k, v in mapping.items()}
        ordered = []
        all_found = True
        for lbl in atomic_labels:
            nl = _norm_key(lbl)
            nf = _norm_key(_format_atomic_label(lbl))
            if nl in norm_map:
                ordered.append(norm_map[nl])
            elif nf in norm_fmt_map:
                ordered.append(norm_fmt_map[nf])
            else:
                all_found = False
                break
        if all_found and len(ordered) == len(atomic_labels):
            return ordered
    return [mapping[k] for k in keys]


def _auto_find_indexed_models(artifact_dir, jenis_key, nama_model, expected_len=None):
    target_soil = jenis_key.lower()
    low_name = str(nama_model).lower()
    if "xgb" in low_name:
        prefixes = ("xgb", "xgboost")
        exts = (".json", ".ubj")
    elif "ada" in low_name:
        prefixes = ("ada", "adaboost")
        exts = (".joblib", ".pkl", ".sav")
    else:
        return []

    found = []
    for fname in sorted(os.listdir(artifact_dir)):
        fpath = os.path.join(artifact_dir, fname)
        if not os.path.isfile(fpath):
            continue
        low = fname.lower()
        if not low.endswith(exts):
            continue
        for pref in prefixes:
            m = re.match(
                rf"^{re.escape(pref)}[_\-]{re.escape(target_soil)}[_\-](\d+)\.(json|ubj|joblib|pkl|sav)$",
                low,
            )
            if m:
                found.append((int(m.group(1)), fname))
                break

    if not found:
        return []
    found.sort(key=lambda pair: pair[0])
    if expected_len is not None and len(found) != expected_len:
        return []
    return [fname for _, fname in found]


def _summarize_model_file_label(file_entries):
    if not file_entries:
        return "-"
    if len(file_entries) == 1:
        return file_entries[0]
    return f"{file_entries[0]} ... {file_entries[-1]} ({len(file_entries)} file)"


def _extract_binary_proba_one(est, raw_arr):
    arr = np.asarray(raw_arr, dtype=float)
    classes = list(getattr(est, "classes_", []))
    if arr.ndim == 2:
        if arr.shape[1] >= 2:
            if 1 in classes:
                return float(arr[0, classes.index(1)])
            return float(arr[0, 1])
        if arr.shape[1] == 1:
            if classes == [1]:
                return float(arr[0, 0])
            if classes == [0]:
                return 0.0
            return float(arr[0, 0])
    if arr.ndim == 1:
        return float(arr[0])
    return None


def _predict_binary_est(est, x_sc):
    raw_pred = est.predict(x_sc)
    val = np.asarray(raw_pred).reshape(-1)[0]
    try:
        bit = 1 if int(round(float(val))) == 1 else 0
    except (ValueError, TypeError):
        bit = 1 if str(val).strip().lower() in ("1", "true", "ya", "kurang") else 0

    p1 = None
    if hasattr(est, "predict_proba"):
        try:
            probs = est.predict_proba(x_sc)
            p1 = _extract_binary_proba_one(est, probs)
        except Exception:
            p1 = None
    return bit, p1


def _predict_multilabel_model(model, x_sc, atomic_labels):
    n_labels = len(atomic_labels)

    # Kasus 1: list/tuple berisi estimator per label (mis. 9 file xgb_*.json)
    if isinstance(model, (list, tuple)):
        bits, prob_ones = [], []
        for est in model:
            b, p1 = _predict_binary_est(est, x_sc)
            bits.append(b)
            prob_ones.append(p1)
        return bits, prob_ones

    # Kasus 2: dict wrapper atau mapping label/indeks -> estimator
    if isinstance(model, dict):
        inner = _pick_key(model, ("model", "classifier", "estimator", "pipeline"))
        if inner is not None and not isinstance(inner, (str, int, float, list, tuple)):
            return _predict_multilabel_model(inner, x_sc, atomic_labels)
        inner_list = _pick_key(model, ("estimators", "models"))
        if isinstance(inner_list, (list, tuple)):
            return _predict_multilabel_model(inner_list, x_sc, atomic_labels)
        ordered_ests = _order_dict_model_entries(model, atomic_labels)
        bits, prob_ones = [], []
        for est in ordered_ests:
            b, p1 = _predict_binary_est(est, x_sc)
            bits.append(b)
            prob_ones.append(p1)
        return bits, prob_ones

    # Kasus 3: MultiOutputClassifier / ClassifierChain / Pipeline
    raw_pred = np.asarray(model.predict(x_sc)).reshape(-1)
    bits = []
    for v in raw_pred:
        try:
            bits.append(1 if int(round(float(v))) == 1 else 0)
        except (ValueError, TypeError):
            bits.append(1 if str(v).strip().lower() in ("1", "true", "ya", "kurang") else 0)

    prob_ones = [None] * len(bits)
    if hasattr(model, "predict_proba"):
        try:
            raw_probs = model.predict_proba(x_sc)
            if isinstance(raw_probs, list):
                # MultiOutputClassifier mengembalikan list array (satu per target)
                est_source = model.steps[-1][1] if (hasattr(model, "steps") and model.steps) else model
                est_list = getattr(est_source, "estimators_", None)
                prob_ones = []
                for idx, arr in enumerate(raw_probs):
                    est_i = est_list[idx] if (est_list is not None and idx < len(est_list)) else None
                    prob_ones.append(_extract_binary_proba_one(est_i, arr))
            else:
                arr = np.asarray(raw_probs, dtype=float)
                if arr.ndim == 2 and arr.shape[1] == len(bits):
                    # ClassifierChain mengembalikan ndarray (n_samples, n_outputs)
                    prob_ones = [float(arr[0, idx]) for idx in range(arr.shape[1])]
                elif arr.ndim == 2 and arr.shape[1] == 2 and len(bits) == 1:
                    prob_ones = [float(arr[0, 1])]
        except Exception:
            prob_ones = [None] * len(bits)

    if len(bits) != n_labels and n_labels > 0:
        raise ValueError(
            f"Jumlah output prediksi ({len(bits)}) tidak sama dengan jumlah atomic_labels ({n_labels})."
        )
    return bits, prob_ones


@st.cache_resource(show_spinner="Memuat model AI...")
def load_artifacts(artifact_dir="model_artifacts"):
    if not os.path.isabs(artifact_dir):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidate_dir = os.path.join(base_dir, artifact_dir)
        if os.path.isdir(candidate_dir):
            artifact_dir = candidate_dir

    meta_path = os.path.join(artifact_dir, "metadata.json")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"File metadata.json tidak ditemukan di folder: {artifact_dir}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if "tanah" not in meta or not isinstance(meta["tanah"], dict):
        raise KeyError(
            f"Key 'tanah' tidak ditemukan di metadata.json. Key yang tersedia: {list(meta.keys())}"
        )

    avail_files = sorted(os.listdir(artifact_dir))
    all_jenis_keys = [str(k).strip().upper() for k in meta["tanah"].keys()]

    tahun_referensi = int(meta.get("tahun_referensi", TAHUN_REFERENSI))
    batas_umur_muda = float(meta.get("batas_umur_muda", BATAS_UMUR_MUDA_DEFAULT))
    tipe_model_root = str(meta.get("tipe_model", "")).strip()
    root_atomic_labels = _parse_atomic_labels(meta.get("atomic_labels"))

    scaler_keys = ("scaler_file", "scaler", "scaler_path", "preprocessor_file")
    le_keys = (
        "label_encoder_file",
        "le_file",
        "encoder_file",
        "label_encoder",
        "le",
        "encoder",
        "label_encoder_path",
        "le_path",
        "target_encoder_file",
    )
    scaler_pattern = r"(^|[_\-.])(robust[_\-]?scaler|scaler|preprocessor)([_\-.]|$)"
    le_pattern = r"(^|[_\-.])(label[_\-]?encoder|encoder|le)([_\-.]|$)"

    bundle = {
        "meta": meta,
        "tanah": {},
        "artifact_dir": artifact_dir,
        "tahun_referensi": tahun_referensi,
        "batas_umur_muda": batas_umur_muda,
        "tipe_model": tipe_model_root,
        "atomic_labels": root_atomic_labels,
    }

    for jenis, info in meta["tanah"].items():
        jenis_key = str(jenis).strip().upper()
        if not isinstance(info, dict):
            raise ValueError(f"Struktur metadata untuk tanah '{jenis_key}' tidak valid.")

        atomic_labels = _parse_atomic_labels(info.get("atomic_labels")) or root_atomic_labels
        tipe_lower = (str(info.get("tipe_model", tipe_model_root)) or "").lower()
        is_multilabel_hint = bool(atomic_labels) or ("multi" in tipe_lower) or ("binary" in tipe_lower)

        scaler_raw = _pick_key(info, scaler_keys) or _pick_key(meta, scaler_keys)
        scaler_path = _resolve_artifact_path(artifact_dir, scaler_raw) if scaler_raw else None
        if not scaler_path or not os.path.isfile(scaler_path):
            detected_scaler = _auto_find_file(artifact_dir, jenis_key, all_jenis_keys, scaler_pattern)
            if detected_scaler:
                scaler_path = detected_scaler
        if not scaler_path or not os.path.isfile(scaler_path):
            raise FileNotFoundError(
                f"File scaler untuk tanah '{jenis_key}' tidak ditemukan "
                f"(nilai metadata: {scaler_raw!r}). "
                f"Key tanah: {list(info.keys())} | Isi folder: {avail_files}"
            )
        scaler = joblib.load(scaler_path)

        # Label encoder hanya wajib untuk mode single-label (bukan multi-label/atomic_labels)
        le_raw = _pick_key(info, le_keys) or _pick_key(meta, le_keys)
        le_path = _resolve_artifact_path(artifact_dir, le_raw) if le_raw else None
        if (not le_path or not os.path.isfile(le_path)) and not is_multilabel_hint:
            detected_le = _auto_find_file(artifact_dir, jenis_key, all_jenis_keys, le_pattern)
            if detected_le:
                le_path = detected_le

        le = None
        if le_path and os.path.isfile(le_path):
            le = joblib.load(le_path)

        if le is None and not is_multilabel_hint:
            raise FileNotFoundError(
                f"Tidak ditemukan 'label_encoder' maupun 'atomic_labels' untuk tanah '{jenis_key}'. "
                f"Key tanah: {list(info.keys())} | Key root: {list(meta.keys())} | Isi folder: {avail_files}"
            )

        mode = "multilabel" if (is_multilabel_hint and le is None) else "singlelabel"

        raw_models = _pick_key(info, ("models", "model_files"))
        if not isinstance(raw_models, dict) or not raw_models:
            raise KeyError(
                f"Daftar 'models' untuk tanah '{jenis_key}' tidak ditemukan atau kosong. "
                f"Key tanah: {list(info.keys())}"
            )

        models = {}
        model_info = {}
        for nama_model, m_info in raw_models.items():
            loaded_obj = None
            file_labels = []
            meta_model_clean = {}

            if isinstance(m_info, list):
                est_list = []
                for entry in m_info:
                    est, fl = _load_single_estimator(artifact_dir, entry, nama_model)
                    est_list.append(est)
                    if fl:
                        file_labels.append(fl)
                loaded_obj = est_list
                meta_model_clean = {"file": _summarize_model_file_label(file_labels)}

            elif isinstance(m_info, str):
                loaded_obj, fl = _load_single_estimator(artifact_dir, m_info, nama_model)
                file_labels = [fl] if fl else []
                meta_model_clean = {"file": _summarize_model_file_label(file_labels)}

            elif isinstance(m_info, dict):
                meta_model_clean = dict(m_info)
                multi_ref = _pick_key(
                    m_info,
                    (
                        "files",
                        "model_files",
                        "estimator_files",
                        "estimators",
                        "label_files",
                        "per_label_files",
                        "paths",
                        "model_paths",
                    ),
                )
                single_ref = _pick_key(m_info, ("file", "model_file", "path", "filename"))
                prefix_ref = _pick_key(m_info, ("file_prefix", "prefix"))

                if isinstance(multi_ref, list):
                    est_list = []
                    for entry in multi_ref:
                        est, fl = _load_single_estimator(artifact_dir, entry, nama_model)
                        est_list.append(est)
                        if fl:
                            file_labels.append(fl)
                    loaded_obj = est_list

                elif isinstance(multi_ref, dict):
                    ordered_entries = _order_dict_model_entries(multi_ref, atomic_labels)
                    est_list = []
                    for entry in ordered_entries:
                        est, fl = _load_single_estimator(artifact_dir, entry, nama_model)
                        est_list.append(est)
                        if fl:
                            file_labels.append(fl)
                    loaded_obj = est_list

                elif isinstance(single_ref, list):
                    est_list = []
                    for entry in single_ref:
                        est, fl = _load_single_estimator(artifact_dir, entry, nama_model)
                        est_list.append(est)
                        if fl:
                            file_labels.append(fl)
                    loaded_obj = est_list

                elif isinstance(single_ref, str):
                    p_try = _resolve_artifact_path(artifact_dir, single_ref)
                    if p_try and os.path.isfile(p_try):
                        loaded_obj, fl = _load_single_estimator(artifact_dir, p_try, nama_model)
                        file_labels = [fl] if fl else []

                elif isinstance(prefix_ref, str):
                    pref_norm = os.path.basename(prefix_ref.replace("\\", "/")).lower()
                    matched = []
                    for fname in sorted(os.listdir(artifact_dir)):
                        fpath = os.path.join(artifact_dir, fname)
                        if not os.path.isfile(fpath):
                            continue
                        low = fname.lower()
                        if low.startswith(pref_norm) and low.endswith((".json", ".ubj", ".joblib", ".pkl", ".sav")):
                            m_idx = re.search(r"(\d+)\.(json|ubj|joblib|pkl|sav)$", low)
                            sort_key = int(m_idx.group(1)) if m_idx else 999999
                            matched.append((sort_key, fname))
                    matched.sort(key=lambda pair: pair[0])
                    if matched:
                        est_list = []
                        for _, fname in matched:
                            est, fl = _load_single_estimator(artifact_dir, fname, nama_model)
                            est_list.append(est)
                            if fl:
                                file_labels.append(fl)
                        loaded_obj = est_list

                # Fallback 1: dict langsung memetakan indeks/label -> nama file model
                if loaded_obj is None:
                    dict_file_candidates = {
                        k: v
                        for k, v in m_info.items()
                        if isinstance(v, str) and v.lower().endswith((".json", ".ubj", ".joblib", ".pkl", ".sav"))
                    }
                    if len(dict_file_candidates) >= 2:
                        ordered_entries = _order_dict_model_entries(dict_file_candidates, atomic_labels)
                        est_list = []
                        for entry in ordered_entries:
                            est, fl = _load_single_estimator(artifact_dir, entry, nama_model)
                            est_list.append(est)
                            if fl:
                                file_labels.append(fl)
                        loaded_obj = est_list

                # Fallback 2: auto-detect file terindeks (mis. xgb_gambut_0..8.json) atau ada_gambut.joblib
                if loaded_obj is None:
                    indexed = _auto_find_indexed_models(
                        artifact_dir,
                        jenis_key,
                        nama_model,
                        expected_len=len(atomic_labels) if atomic_labels else None,
                    )
                    if indexed:
                        est_list = []
                        for fname in indexed:
                            est, fl = _load_single_estimator(artifact_dir, fname, nama_model)
                            est_list.append(est)
                            if fl:
                                file_labels.append(fl)
                        loaded_obj = est_list
                    elif "ada" in str(nama_model).lower():
                        ada_single = _auto_find_file(
                            artifact_dir,
                            jenis_key,
                            all_jenis_keys,
                            r"(^|[_\-.])(ada|adaboost)([_\-.]|$)",
                            allowed_exts=(".joblib", ".pkl", ".sav"),
                        )
                        if ada_single:
                            loaded_obj, fl = _load_single_estimator(artifact_dir, ada_single, nama_model)
                            file_labels = [fl] if fl else []

                if loaded_obj is None:
                    raise FileNotFoundError(
                        f"File model '{nama_model}' untuk tanah '{jenis_key}' tidak ditemukan "
                        f"(isi metadata model: {m_info!r}). Isi folder: {avail_files}"
                    )
                meta_model_clean["file"] = _summarize_model_file_label(file_labels)
            else:
                raise ValueError(
                    f"Format metadata model '{nama_model}' untuk tanah '{jenis_key}' tidak valid."
                )

            models[nama_model] = loaded_obj
            model_info[nama_model] = meta_model_clean

        if not models:
            raise ValueError(f"Tidak ada model yang berhasil dimuat untuk tanah '{jenis_key}'.")

        features_raw = _pick_key(info, ("features", "feature_names", "feature_cols", "selected_features"))
        if not features_raw:
            raise KeyError(
                f"Daftar fitur untuk tanah '{jenis_key}' tidak ditemukan. "
                f"Key tanah: {list(info.keys())}"
            )

        best_model = _pick_key(info, ("best_model", "best_model_name", "best"))
        if not best_model or best_model not in models:
            best_model = next(iter(models))

        bundle["tanah"][jenis_key] = {
            "mode": mode,
            "features": list(features_raw),
            "atomic_labels": atomic_labels,
            "scaler": scaler,
            "le": le,
            "models": models,
            "model_info": model_info,
            "best_model": best_model,
        }
    return bundle


def prediksi_status_hara(data_blok, bundle, pilih_model=None):
    jenis = str(data_blok.get("Jenis Tanah", "")).strip().upper()
    if jenis not in bundle["tanah"]:
        daftar = ", ".join(sorted(bundle["tanah"].keys()))
        raise ValueError(f"Jenis tanah '{jenis}' tidak tersedia di metadata. Pilihan: {daftar}")

    t = bundle["tanah"][jenis]
    nama_model = pilih_model or t["best_model"]
    if nama_model not in t["models"]:
        raise ValueError(f"Model '{nama_model}' tidak tersedia untuk tanah {jenis}.")

    tahun_ref = bundle.get("tahun_referensi", TAHUN_REFERENSI)
    batas_muda = bundle.get("batas_umur_muda", BATAS_UMUR_MUDA_DEFAULT)
    row_full = lengkapi_fitur_blok(data_blok, tahun_ref=tahun_ref, batas_umur_muda=batas_muda)
    x_in = pd.DataFrame([{col: row_full.get(col, np.nan) for col in t["features"]}])
    x_in = x_in.apply(pd.to_numeric, errors="coerce")

    kolom_kosong = [col for col in t["features"] if pd.isna(x_in.iloc[0][col])]
    if kolom_kosong:
        raise ValueError(
            "Beberapa fitur numerik belum terisi atau tidak valid: " + ", ".join(kolom_kosong)
        )

    x_sc = pd.DataFrame(t["scaler"].transform(x_in), columns=t["features"])
    model = t["models"][nama_model]

    if t["mode"] == "multilabel":
        atomic_labels = t["atomic_labels"]
        pred_bits, prob_ones = _predict_multilabel_model(model, x_sc, atomic_labels)
        pred_label = _format_multilabel_summary(pred_bits, atomic_labels)

        proba_info = None
        if prob_ones and any(p is not None for p in prob_ones):
            rows_p = []
            for bit, lbl, p1 in zip(pred_bits, atomic_labels, prob_ones):
                rows_p.append(
                    {
                        "Status Hara": _format_atomic_label(lbl),
                        "Prediksi": "Kurang" if int(bit) == 1 else "Cukup",
                        "Probabilitas (%)": np.nan if p1 is None else round(float(p1) * 100.0, 2),
                    }
                )
            proba_info = (
                pd.DataFrame(rows_p)
                .sort_values("Probabilitas (%)", ascending=False, na_position="last")
                .reset_index(drop=True)
            )
        return pred_label, nama_model, row_full, proba_info

    # Mode legacy single-label (jika suatu saat memakai label_encoder)
    raw_pred = model.predict(x_sc)
    pred_enc = int(np.asarray(raw_pred).flatten()[0])
    pred_label = " ".join(str(t["le"].inverse_transform([pred_enc])[0]).split())

    proba_info = None
    if hasattr(model, "predict_proba"):
        try:
            probs = np.asarray(model.predict_proba(x_sc))[0]
            classes = [" ".join(str(c).split()) for c in t["le"].classes_]
            if len(probs) == len(classes):
                proba_info = (
                    pd.DataFrame(
                        {"Status Hara": classes, "Probabilitas (%)": np.round(probs * 100.0, 2)}
                    )
                    .sort_values("Probabilitas (%)", ascending=False)
                    .reset_index(drop=True)
                )
        except Exception:
            proba_info = None

    return pred_label, nama_model, row_full, proba_info


def go_to(page_name):
    st.session_state["page"] = page_name
    st.rerun()


def get_default_feature_value(feat_name):
    nama = _norm_key(feat_name)
    defaults = {
        "n daun": 2.40,
        "p daun": 0.15,
        "k daun": 1.00,
        "mg daun": 0.25,
        "ca daun": 0.60,
        "b daun": 15.0,
        "cu daun": 5.0,
        "zn daun": 15.0,
        "ph tanah": 5.0,
        "n tanah": 0.50,
        "p tanah tersedia": 20.0,
        "p tanah": 20.0,
        "k tanah": 0.40,
        "mg tanah": 1.50,
        "ca tanah": 8.0,
    }
    if nama in defaults:
        return defaults[nama]
    if "ph" in nama:
        return 5.0
    if "zn daun" in nama:
        return 15.0
    if "cu daun" in nama:
        return 5.0
    if "b daun" in nama:
        return 15.0
    return 1.00


if "page" not in st.session_state:
    st.session_state["page"] = "Beranda"

artifact_error = None
bundle = None
try:
    bundle = load_artifacts("model_artifacts")
except Exception as exc:
    artifact_error = str(exc)

TAHUN_REF_AKTIF = bundle["tahun_referensi"] if bundle is not None else TAHUN_REFERENSI
BATAS_MUDA_AKTIF = bundle["batas_umur_muda"] if bundle is not None else BATAS_UMUR_MUDA_DEFAULT

with st.sidebar:
    st.markdown("### NutriPalm Smart")
    st.caption("Klasifikasi Status Hara & Rekomendasi Dosis Pupuk Kelapa Sawit")
    st.divider()

    nav_options = ["Beranda", "Analisis & Rekomendasi", "Panduan & Info Model"]
    for nav in nav_options:
        if st.button(
            nav,
            key=f"nav_{nav}",
            type="primary" if st.session_state["page"] == nav else "secondary",
            width="stretch",
        ):
            if st.session_state["page"] != nav:
                go_to(nav)

    st.divider()
    if bundle is not None:
        st.success("Artefak model aktif")
        for j_key, j_val in bundle["tanah"].items():
            mode_txt = "Multi-label" if j_val["mode"] == "multilabel" else "Single-label"
            st.caption(
                f"**{j_key}**: {len(j_val['features'])} fitur | {mode_txt} | Terbaik: {j_val['best_model']}"
            )
    else:
        st.error("Gagal memuat model_artifacts")


def render_beranda():
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Sistem Pendukung Keputusan Agronomi Kelapa Sawit</div>
            <h1 class="hero-title">NutriPalm Smart</h1>
            <p class="hero-subtitle">
                Platform analisis status hara daun dan tanah untuk lahan <strong>Gambut</strong> dan
                <strong>Mineral</strong> berbasis model Machine Learning (<strong>XGBoost</strong> &amp;
                <strong>AdaBoost</strong>), dilengkapi replikasi penuh formula Excel sheet
                <code>Data</code> kolom <code>X:BB</code> untuk kategori hara, kesimpulan, dan dosis
                pupuk Tunggal maupun Majemuk.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_cta1, col_cta2, _ = st.columns([1.4, 1.3, 2.3])
    with col_cta1:
        if st.button("Mulai Analisis & Input Data", type="primary", width="stretch"):
            go_to("Analisis & Rekomendasi")
    with col_cta2:
        if st.button("Lihat Info Model & Fitur", type="secondary", width="stretch"):
            go_to("Panduan & Info Model")

    st.space("small")

    fitur_summary = "14 / 12"
    if bundle is not None and "GAMBUT" in bundle["tanah"] and "MINERAL" in bundle["tanah"]:
        fitur_summary = (
            f"{len(bundle['tanah']['GAMBUT']['features'])} / {len(bundle['tanah']['MINERAL']['features'])}"
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jenis Lahan", "2 Tipe", "Gambut & Mineral", border=True)
    m2.metric("Fitur Input Model", fitur_summary, "Gambut / Mineral", border=True)
    m3.metric("Formula Dosis Excel", "10 Pupuk", "Tunggal (6) & Majemuk (4)", border=True)
    m4.metric(
        "Tahun Referensi",
        str(TAHUN_REF_AKTIF),
        f"Muda < {BATAS_MUDA_AKTIF:g} thn | Dewasa ≥ {BATAS_MUDA_AKTIF:g} thn",
        border=True,
    )

    st.subheader("Cakupan Perhitungan yang Sudah Diselaraskan dengan Excel")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### Kategori Status Hara & Kesimpulan (`X:AK`)")
            st.markdown(
                f"""
- **8 unsur daun (`X:AE`):** `N`, `P`, `K`, `Mg`, `Ca` dibedakan menurut umur `< {BATAS_MUDA_AKTIF:g}` vs `≥ {BATAS_MUDA_AKTIF:g}` tahun; `B`, `Cu`, `Zn` tanpa pembagian umur.
- **5 unsur tanah (`AF:AJ`):** `N`, `P Tersedia`, `K`, `Mg`, `Ca`.
- **Kesimpulan rule-based (`AK`):** mengevaluasi `N, P, K, Mg, Ca, B` daun dan `N, P, K` tanah (`Defisiensi`/`Sangat Rendah`/`Rendah`), ditampilkan berdampingan dengan prediksi model AI.
                """
            )
    with c2:
        with st.container(border=True):
            st.markdown("#### Dua Skema Rekomendasi Pupuk (`AQ:BB`)")
            st.markdown(
                """
- **Pupuk Tunggal (`AQ:AW`):** `Urea`, `RockPhospat`, `MOP`, `Kieserite`, `Borate`, `Cu`, dan `Total`.
- **Pupuk Majemuk + Tunggal (`AX:BB`):** `NPK 13:6:27:4`, `Borate`, `Dolomite`, `Cu`, dan `Total`.
- Output disajikan dalam **kg/pokok/tahun**, **kg/Ha/tahun** (`× SPH`), dan **total kg/blok/tahun** (`× Jumlah Pokok`).
                """
            )

    st.subheader("Alur Penggunaan Aplikasi")
    s1, s2, s3 = st.columns(3)
    with s1:
        with st.container(border=True):
            st.markdown("**1. Pilih Jenis Tanah & Isi Blok**")
            st.caption("Pilih `GAMBUT` atau `MINERAL`, lalu masukkan tahun tanam, luas lahan, jumlah pokok, dan history yield.")
    with s2:
        with st.container(border=True):
            st.markdown("**2. Input Data Hara**")
            st.caption("Masukkan hasil uji laboratorium daun dan tanah. Kategori `X:AJ` dihitung otomatis tanpa perlu memilih manual.")
    with s3:
        with st.container(border=True):
            st.markdown("**3. Bandingkan AI vs Excel & Ekspor**")
            st.caption("Tinjau kesimpulan AI dan rumus Excel (`AK`), kedua skema dosis pupuk (`AQ:BB`), lalu unduh laporan CSV.")


def render_analisis():
    st.title("Analisis Status Hara & Rekomendasi Pupuk")
    st.caption(
        "Ganti angka bawaan dengan hasil uji laboratorium blok Anda. Seluruh kategori hara (`X:AJ`), "
        "kesimpulan (`AK`), dan dosis pupuk (`AQ:BB`) dihitung otomatis sesuai sheet `Data`."
    )

    if artifact_error is not None or bundle is None:
        st.error(f"Artefak model belum dapat dimuat: {artifact_error}")
        st.info("Pastikan folder `model_artifacts/` berada sejajar dengan `app.py` dan berisi `metadata.json` beserta seluruh file model.")
        return

    pilihan_tanah = sorted(bundle["tanah"].keys())
    col_top1, col_top2 = st.columns([1.2, 1.8])
    with col_top1:
        jenis_tanah = st.segmented_control(
            "Jenis Tanah Blok",
            options=pilihan_tanah,
            default=pilihan_tanah[0],
            required=True,
            key="pilih_jenis_tanah",
        )

    info_tanah = bundle["tanah"][jenis_tanah]
    model_list = list(info_tanah["models"].keys())
    default_idx = model_list.index(info_tanah["best_model"]) if info_tanah["best_model"] in model_list else 0
    with col_top2:
        pilih_model = st.selectbox(
            "Model Klasifikasi Status Hara",
            options=model_list,
            index=default_idx,
            help=f"Model terbaik di metadata.json untuk tanah {jenis_tanah}: {info_tanah['best_model']}",
        )

    fitur_model_ui = [
        col for col in info_tanah["features"]
        if _norm_key(col) not in RESERVED_BLOCK_KEYS
    ]
    has_cu_in_model = any(_norm_key(col) in ("cu daun", "cu daun (mg/kg atau ppm)") for col in fitur_model_ui)
    has_zn_in_model = any(_norm_key(col) in ("zn daun", "zn daun (mg/kg atau ppm)") for col in fitur_model_ui)

    with st.form("form_analisis_sawit"):
        st.markdown("#### 1. Informasi Blok & Produksi")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            kode_blok = st.text_input("Nama / Kode Blok", value="Blok A1")
        with b2:
            tahun_tanam = st.number_input(
                "Tahun Tanam (C)",
                min_value=1980,
                max_value=max(TAHUN_REFERENSI, TAHUN_REF_AKTIF),
                value=min(2016, TAHUN_REF_AKTIF),
                step=1,
            )
        with b3:
            luas_ha = st.number_input("Luas Blok (Ha) (E)", min_value=0.01, value=15.0, step=0.5, format="%.2f")
        with b4:
            jumlah_pokok = st.number_input("Jumlah Pokok (F)", min_value=1, value=2033, step=10)

        history_yield = st.number_input(
            "History Yield (ton TBS/Ha/thn) (AM)",
            min_value=0.0,
            value=8.05,
            step=0.5,
            format="%.2f",
            help="Target Yield (AP) = 1,10 × History Yield; History Produksi (AL) = AM × Luas; Target Produksi (AO) = AP × Luas.",
        )

        st.markdown(f"#### 2. Parameter Hara Model untuk Tanah `{jenis_tanah}` ({len(info_tanah['features'])} Fitur Total)")
        fitur_inputs = {}
        n_cols = 3
        cols = st.columns(n_cols)
        for idx, feat in enumerate(fitur_model_ui):
            with cols[idx % n_cols]:
                fitur_inputs[feat] = st.number_input(
                    label=feat,
                    value=float(get_default_feature_value(feat)),
                    step=0.01,
                    format="%.3f",
                    key=f"feat_{jenis_tanah}_{idx}",
                )

        # Input opsional Cu & Zn Daun jika tidak termasuk fitur model (kasus lahan MINERAL)
        cu_opsional = np.nan
        zn_opsional = np.nan
        if not has_cu_in_model or not has_zn_in_model:
            st.markdown("#### 3. Input Opsional Hara Mikro Daun (Tidak Masuk Fitur Model AI)")
            st.caption(
                "Pada lahan `MINERAL`, kolom `Cu Daun` dan `Zn Daun` umumnya kosong di dataset Excel. "
                "Biarkan kosong jika tidak ada hasil lab — jika `Cu Daun` kosong maka dosis `Cu (AV/BA)` otomatis `0`."
            )
            op1, op2 = st.columns(2)
            if not has_cu_in_model:
                with op1:
                    val_cu = st.number_input(
                        "Cu Daun (mg/kg atau ppm) — opsional",
                        value=None,
                        step=0.1,
                        format="%.2f",
                        placeholder="Kosongkan jika tidak diuji",
                        key=f"opt_cu_{jenis_tanah}",
                    )
                    cu_opsional = np.nan if val_cu is None else float(val_cu)
            if not has_zn_in_model:
                with op2:
                    val_zn = st.number_input(
                        "Zn Daun (mg/kg atau ppm) — opsional",
                        value=None,
                        step=0.1,
                        format="%.2f",
                        placeholder="Kosongkan jika tidak diuji",
                        key=f"opt_zn_{jenis_tanah}",
                    )
                    zn_opsional = np.nan if val_zn is None else float(val_zn)

        submitted = st.form_submit_button(
            "Jalankan Analisis & Hitung Rekomendasi",
            type="primary",
            width="stretch",
        )

    if submitted:
        data_blok = {
            "Jenis Tanah": jenis_tanah,
            "Tahun Tanam": tahun_tanam,
            "Luas": luas_ha,
            "Jumlah Pokok": jumlah_pokok,
            "History Yield": history_yield,
        }
        data_blok.update(fitur_inputs)

        data_excel = dict(data_blok)
        if not has_cu_in_model and pd.notna(cu_opsional):
            data_excel["Cu Daun"] = cu_opsional
        if not has_zn_in_model and pd.notna(zn_opsional):
            data_excel["Zn Daun"] = zn_opsional

        try:
            pred_label, model_dipakai, _, proba_df = prediksi_status_hara(
                data_blok, bundle, pilih_model=pilih_model
            )
            calc = hitung_kesimpulan_dan_dosis_excel(
                data_excel,
                tahun_ref=TAHUN_REF_AKTIF,
                batas_umur_muda=BATAS_MUDA_AKTIF,
            )

            st.session_state["last_result"] = {
                "kode_blok": kode_blok,
                "jenis_tanah": jenis_tanah,
                "model_mode": info_tanah["mode"],
                "pred_label": pred_label,
                "model_dipakai": model_dipakai,
                "luas_ha": luas_ha,
                "jumlah_pokok": jumlah_pokok,
                "tahun_tanam": tahun_tanam,
                "history_yield": history_yield,
                "calc": calc,
                "proba_df": proba_df,
                "fitur_inputs": fitur_inputs,
                "cu_opsional": cu_opsional,
                "zn_opsional": zn_opsional,
            }
        except Exception as exc:
            st.error(f"Terjadi kendala saat analisis: {exc}")

    res = st.session_state.get("last_result")
    if res is not None:
        if res["jenis_tanah"] != jenis_tanah:
            st.warning(
                f"Hasil yang tampil saat ini masih berasal dari **{res['jenis_tanah']}**. "
                f"Klik **Jalankan Analisis & Hitung Rekomendasi** untuk memperbarui ke **{jenis_tanah}**."
            )

        calc = res["calc"]
        st.divider()
        st.subheader(f"Hasil Analisis — {res['kode_blok']} ({res['jenis_tanah']})")

        pred_esc = html.escape(res["pred_label"])
        ak_esc = html.escape(calc["kesimpulan_ak"])
        model_esc = html.escape(res["model_dipakai"])
        tanah_esc = html.escape(res["jenis_tanah"])

        if res.get("model_mode") == "multilabel":
            selaras = _label_set_from_summary(res["pred_label"]) == _label_set_from_summary(calc["kesimpulan_ak"])
        else:
            selaras = _norm_key(res["pred_label"]) == _norm_key(calc["kesimpulan_ak"])

        cocok_badge = (
            "Selaras dengan rumus Excel"
            if selaras
            else "Berbeda dari rumus Excel (cek detail kategori di bawah)"
        )

        st.markdown(
            f"""
            <div class="status-banner">
                <div class="status-label">Kesimpulan Status Hara Blok (Prediksi AI vs Rule-Based Excel AK)</div>
                <div class="status-value">AI: {pred_esc}</div>
                <div class="status-meta">
                    <strong>Excel (AK):</strong> {ak_esc}<br/>
                    <strong>Status Keselarasan:</strong> {cocok_badge} |
                    <strong>Model:</strong> {model_esc} |
                    <strong>Lahan:</strong> {tanah_esc}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fase_txt = f"Muda (< {BATAS_MUDA_AKTIF:g} thn)" if calc["is_young"] else f"Dewasa (≥ {BATAS_MUDA_AKTIF:g} thn)"
        k_a, k_b, k_c, k_d = st.columns(4)
        k_a.metric("Umur Tanaman (D)", f"{calc['umur']:.0f} thn", f"{fase_txt} | Ref {TAHUN_REF_AKTIF}", border=True)
        k_b.metric("SPH (G)", f"{calc['sph']:.2f}", f"{res['jumlah_pokok']:,} pokok / {res['luas_ha']:.2f} Ha", border=True)
        k_c.metric("History Produksi (AL)", f"{calc['hist_produksi']:,.2f} ton", f"Yield {res['history_yield']:.2f} ton/Ha", border=True)
        k_d.metric("Target Produksi (AO)", f"{calc['target_produksi']:,.2f} ton", f"Target Yield (AP): {calc['target_yield']:.2f}", border=True)

        st.markdown("#### Kategori Status Hara Otomatis (Rumus Excel `X:AJ`)")
        st.dataframe(calc["tabel_kategori"], width="stretch", hide_index=True)

        st.markdown("#### Rekomendasi Dosis Pupuk (Exact Sheet `Data` Kolom `AQ:BB`)")
        tab_t, tab_m = st.tabs(["Skema 1: Pupuk Tunggal (AQ:AW)", "Skema 2: Pupuk Majemuk + Tunggal (AX:BB)"])
        with tab_t:
            t1, t2, t3 = st.columns(3)
            t1.metric("Total per Pokok (AW)", f"{calc['total_tunggal']:.2f} kg/pokok/thn", border=True)
            t2.metric("Total per Hektare", f"{calc['total_tunggal'] * calc['sph']:,.2f} kg/Ha/thn", border=True)
            t3.metric("Total per Blok", f"{calc['total_tunggal'] * res['jumlah_pokok']:,.2f} kg/thn", border=True)
            st.dataframe(calc["tabel_tunggal"], width="stretch", hide_index=True)

        with tab_m:
            m1, m2, m3 = st.columns(3)
            m1.metric("Total per Pokok (BB)", f"{calc['total_majemuk']:.2f} kg/pokok/thn", border=True)
            m2.metric("Total per Hektare", f"{calc['total_majemuk'] * calc['sph']:,.2f} kg/Ha/thn", border=True)
            m3.metric("Total per Blok", f"{calc['total_majemuk'] * res['jumlah_pokok']:,.2f} kg/thn", border=True)
            st.dataframe(calc["tabel_majemuk"], width="stretch", hide_index=True)

        st.caption(
            "Catatan dari sheet hidden `Formula_Logic`: koefisien rumus dosis pada workbook adalah pendekatan awal "
            "berbasis pola data sumber. Validasi dengan standar agronomi internal kebun sebelum aplikasi lapangan."
        )

        if res["proba_df"] is not None and not res["proba_df"].empty:
            if res.get("model_mode") == "multilabel":
                st.markdown("#### Probabilitas Kekurangan Hara per Label Atomik (Multi-Label)")
                st.caption(
                    "Setiap bar menunjukkan probabilitas independen bahwa unsur tersebut berstatus kurang/rendah "
                    "(nilai antar unsur tidak harus berjumlah 100%)."
                )
            else:
                st.markdown("#### Probabilitas Kelas Prediksi Model AI")

            col_pr1, col_pr2 = st.columns([1.15, 1.35])
            with col_pr1:
                st.dataframe(res["proba_df"], width="stretch", hide_index=True)
            with col_pr2:
                chart_df = res["proba_df"].dropna(subset=["Probabilitas (%)"])
                if not chart_df.empty:
                    st.bar_chart(chart_df.set_index("Status Hara")["Probabilitas (%)"])

        export_row = {
            "Kode Blok": res["kode_blok"],
            "Jenis Tanah": res["jenis_tanah"],
            "Mode Prediksi": res.get("model_mode", "-"),
            "Model AI": res["model_dipakai"],
            "Prediksi Status Hara (AI)": res["pred_label"],
            "Kesimpulan Status Hara (Excel AK)": calc["kesimpulan_ak"],
            "Tahun Tanam (C)": res["tahun_tanam"],
            "Umur Tanaman (D)": calc["umur"],
            "Fase": fase_txt,
            "Luas (Ha) (E)": res["luas_ha"],
            "Jumlah Pokok (F)": res["jumlah_pokok"],
            "SPH (G)": round(calc["sph"], 2),
            "History Yield (AM)": res["history_yield"],
            "History Produksi (AL)": round(calc["hist_produksi"], 2),
            "Target Yield (AP)": round(calc["target_yield"], 2),
            "Target Produksi (AO)": round(calc["target_produksi"], 2),
        }
        for u, v in calc["kat_daun"].items():
            export_row[f"Kategori {u} Daun"] = v
        for u, v in calc["kat_tanah"].items():
            export_row[f"Kategori {u} Tanah"] = v
        for nama_p, dosis in calc["tunggal"].items():
            export_row[f"Tunggal {nama_p} (kg/pokok/thn)"] = dosis
            export_row[f"Tunggal Total Blok {nama_p} (kg/thn)"] = round(dosis * res["jumlah_pokok"], 2)
        export_row["Total Pupuk Tunggal AW (kg/pokok/thn)"] = calc["total_tunggal"]
        export_row["Total Pupuk Tunggal Blok (kg/thn)"] = round(calc["total_tunggal"] * res["jumlah_pokok"], 2)

        for nama_p, dosis in calc["majemuk"].items():
            export_row[f"Majemuk {nama_p} (kg/pokok/thn)"] = dosis
            export_row[f"Majemuk Total Blok {nama_p} (kg/thn)"] = round(dosis * res["jumlah_pokok"], 2)
        export_row["Total Pupuk Majemuk BB (kg/pokok/thn)"] = calc["total_majemuk"]
        export_row["Total Pupuk Majemuk Blok (kg/thn)"] = round(calc["total_majemuk"] * res["jumlah_pokok"], 2)

        export_row.update(res["fitur_inputs"])
        if pd.notna(res["cu_opsional"]):
            export_row["Cu Daun (opsional)"] = res["cu_opsional"]
        if pd.notna(res["zn_opsional"]):
            export_row["Zn Daun (opsional)"] = res["zn_opsional"]

        csv_bytes = pd.DataFrame([export_row]).to_csv(index=False).encode("utf-8")
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in res["kode_blok"])

        st.download_button(
            label="Unduh Laporan Hasil Analisis Lengkap (CSV)",
            data=csv_bytes,
            file_name=f"rekomendasi_{safe_name}.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )


def render_panduan():
    st.title("Panduan & Informasi Model")
    st.caption("Ringkasan artefak dan daftar fitur yang dibaca langsung dari `model_artifacts/metadata.json`.")

    if artifact_error is not None or bundle is None:
        st.error(f"Gagal membaca metadata.json: {artifact_error}")
        return

    meta = bundle["meta"]
    with st.container(border=True):
        st.markdown("### Ringkasan Konfigurasi Metadata")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Tipe Model", str(bundle.get("tipe_model") or "-"), border=True)
        p2.metric("Tahun Referensi", str(bundle.get("tahun_referensi", TAHUN_REFERENSI)), border=True)
        p3.metric("Batas Umur Muda", f"< {bundle.get('batas_umur_muda', BATAS_UMUR_MUDA_DEFAULT):g} thn", border=True)
        p4.metric("Kriteria Terbaik", str(meta.get("kriteria_model_terbaik", "-")), border=True)

        if bundle.get("atomic_labels"):
            st.markdown(f"**Target Multi-Label (`atomic_labels`, {len(bundle['atomic_labels'])} label):**")
            label_chips = "".join(
                f"<span class='info-chip'>{html.escape(_format_atomic_label(lbl))}</span>"
                for lbl in bundle["atomic_labels"]
            )
            st.markdown(label_chips, unsafe_allow_html=True)

        versions = meta.get("versions")
        if isinstance(versions, dict) and versions:
            st.markdown("**Versi Pustaka saat Training (`versions`):**")
            ver_df = pd.DataFrame([{"Library": k, "Versi": str(v)} for k, v in versions.items()])
            st.dataframe(ver_df, width="stretch", hide_index=True)

    for jenis_key, info in bundle["tanah"].items():
        with st.container(border=True):
            st.markdown(f"### Tanah `{jenis_key}`")
            mode_label = "Multi-label" if info["mode"] == "multilabel" else "Single-label"
            st.markdown(
                f"Mode: **`{mode_label}`** | Model terbaik: **`{info['best_model']}`** | Jumlah fitur: **`{len(info['features'])}`**"
            )
            chips = "".join(f"<span class='info-chip'>{html.escape(str(f))}</span>" for f in info["features"])
            st.markdown(chips, unsafe_allow_html=True)

            rows_m = []
            for nama_m, m_meta in info["model_info"].items():
                baris = {"Model": nama_m, "File": m_meta.get("file", "-")}
                for k, v in m_meta.items():
                    if k == "file":
                        continue
                    if isinstance(v, (int, float, str, bool)):
                        baris[k] = v
                    elif isinstance(v, dict):
                        for sk, sv in v.items():
                            if isinstance(sv, (int, float, str, bool)):
                                baris[f"{k}.{sk}"] = sv
                rows_m.append(baris)
            if rows_m:
                st.dataframe(pd.DataFrame(rows_m), width="stretch", hide_index=True)

    st.space("small")
    if st.button("Kembali ke Analisis & Rekomendasi", type="primary"):
        go_to("Analisis & Rekomendasi")


if st.session_state["page"] == "Beranda":
    render_beranda()
elif st.session_state["page"] == "Analisis & Rekomendasi":
    render_analisis()
else:
    render_panduan()
