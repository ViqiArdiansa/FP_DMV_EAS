# -*- coding: utf-8 -*-
"""
FP_DMV — Dashboard Analitik Online Retail II
============================================
Final Project Data Mining & Visualization.

Aplikasi Streamlit ini merupakan versi interaktif dari notebook `FP_of_DMV.ipynb`
dan mencakup alur analisis berikut:

    1. Preprocessing & kualitas data (duplikat, missing value, StockCode, deskripsi,
       klasifikasi transaksi)
    2. Eksplorasi pola waktu (bulan, hari, jam, audit akhir pekan)
    3. Analisis revenue (tren, pertumbuhan MoM, revenue driver)
    4. Analisis performa produk
    5. Segmentasi pelanggan (RFM)
    6. Market Basket Analysis (support, confidence, lift)

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run FP_DMV.py        # FP_DMV.app adalah salinan identik dari berkas ini

Dataset: `online_retail_II.xlsx` (UCI Online Retail II). Unggah melalui sidebar, atau
letakkan berkas tersebut pada folder yang sama dengan aplikasi.
"""

import io
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import sparse

# ----------------------------------------------------------------------------
# KONFIGURASI HALAMAN
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Online Retail II — Dashboard Analitik",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {padding-top: 2rem; padding-bottom: 3rem;}
        div[data-testid="stMetric"] {
            background: rgba(120, 130, 160, 0.08);
            border: 1px solid rgba(120, 130, 160, 0.20);
            border-radius: 12px;
            padding: 14px 16px;
        }
        div[data-testid="stMetricLabel"] p {font-size: 0.82rem; opacity: 0.8;}
        h1, h2, h3 {letter-spacing: -0.01em;}
        .note-box {
            border-left: 4px solid #4C78A8;
            background: rgba(76, 120, 168, 0.08);
            padding: 0.75rem 1rem;
            border-radius: 6px;
            margin: 0.5rem 0 1rem 0;
            font-size: 0.93rem;
        }
        .warn-box {
            border-left: 4px solid #F58518;
            background: rgba(245, 133, 24, 0.09);
            padding: 0.75rem 1rem;
            border-radius: 6px;
            margin: 0.5rem 0 1rem 0;
            font-size: 0.93rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# KONSTANTA
# ----------------------------------------------------------------------------
REQUIRED = ["Invoice", "StockCode", "Description", "Quantity",
            "InvoiceDate", "Price", "Customer ID", "Country"]
RENAME_MAP = {"InvoiceNo": "Invoice", "UnitPrice": "Price",
              "CustomerID": "Customer ID", "Customer Id": "Customer ID",
              "Stock Code": "StockCode"}
LOCAL_CANDIDATES = ["online_retail_II.xlsx", "online_retail_II.csv",
                    "Online_Retail_Preprocessed.csv", "data/online_retail_II.xlsx"]

# Kode non-produk pada tahap cleaning (sesuai notebook)
NON_PRODUCT_CODES = ["D", "M", "m", "POST", "DOT", "C2", "ADJUST", "ADJUST2",
                     "AMAZONFEE", "BANK CHARGES"]
# Kode non-produk untuk analisis produk fisik / basket (huruf besar, sudah dinormalisasi)
NON_PRODUCT_ANALYSIS = ["M", "D", "DOT", "POST", "C2", "ADJUST", "ADJUST2",
                        "AMAZONFEE", "BANK CHARGES"]

COND_KW = ["DAMAGED", "DAMAGE", "DAMAGES", "MISSING", "WET", "BROKEN",
           "CRUSHED", "DIRTY", "SMASHED", "BAD QUALITY"]
INV_KW = ["GIVEN AWAY", "NO STOCK", "USED FOR SHOW", "GONE", "FOUND",
          "CANT FIND", "CANNOT FIND", "POOR QUALITY", "REVERSE MISTAKE",
          "CORRECT PREVIOUS ADJUSTMENT"]
OPS_KW = ["EBAY SALES", "SOLD AS", "AMAZON SOLD", "FOR SHOW",
          "INVCD AS", "MAILOUT", "DOTCOM EMAIL"]
OTHER_SPECIAL = ["M", "D", "ADJUST", "ADJUST2", "AMAZONFEE", "BANK CHARGES"]

# Penyeragaman deskripsi yang relatif aman (sesuai notebook)
DESCRIPTION_FIXES = {
    ("22740", "POLKA DOT PEN"): "POLKADOT PEN",
    ("22740", "POLKADOT PENS"): "POLKADOT PEN",
    ("48188", "DOORMAT WELCOME PUPPIES"): "DOOR MAT WELCOME PUPPIES",
    ("84968D", "S/ 16 VINTAGE RED CUTLERY"): "SET OF 16 VINTAGE RED CUTLERY",
}
REVIEW_DESCRIPTIONS = ["AMAZON", "AMAZON ADJUSTMENT", "AMENDMENT",
                       "CARTON QNTY WAS 216 NOT 144 AS STAT",
                       "DOTCOM", "DOTCOM SALES", "?"]

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]
DAY_LABEL_ID = {"Monday": "Senin", "Tuesday": "Selasa", "Wednesday": "Rabu",
                "Thursday": "Kamis", "Friday": "Jumat", "Saturday": "Sabtu",
                "Sunday": "Minggu"}

SALES_COLS = ["Invoice", "StockCode", "StockCode_Normalized", "Description_Final",
              "Quantity", "Price", "InvoiceDate", "Date", "Customer ID", "Country",
              "Transaction_Value", "YearMonth", "DayName", "Hour"]

SEGMENT_STRATEGY = {
    "Champions": "Pelanggan paling bernilai — pertahankan melalui loyalty program dan penawaran eksklusif.",
    "Loyal Customers": "Tingkatkan nilai transaksi melalui bundling dan upselling.",
    "Potential Loyalists": "Dorong pembelian kedua dan ketiga agar berkembang menjadi pelanggan loyal.",
    "Recent Customers": "Bangun pengalaman pembelian pertama yang baik (onboarding, follow-up).",
    "At Risk": "Jalankan kampanye win-back agar pelanggan kembali bertransaksi.",
    "Hibernating": "Berikan promo reaktivasi yang terukur dan hemat biaya.",
}

CATEGORY_RULES = [
    ("Bags", ["BAG", "SHOPPER"]),
    ("Home Decoration", ["HEART", "FRAME", "ORNAMENT", "T-LIGHT", "CANDLE",
                         "DECORATION", "BUNTING", "SIGN"]),
    ("Kitchen & Dining", ["CAKE", "BAKING", "NAPKIN", "BOWL", "KITCHEN", "TEA"]),
    ("Seasonal Products", ["CHRISTMAS", "EASTER", "SANTA", "SNOWFLAKE"]),
    ("Party Supplies", ["PARTY", "PAPER CHAIN", "POPCORN", "BALLOON"]),
    ("Toys & Gifts", ["TOY", "DOLL", "FELTCRAFT", "BUILDING BLOCK"]),
]

PLOT_TEMPLATE = "plotly_white"
COLOR_MAIN = "#4C78A8"


# ----------------------------------------------------------------------------
# FUNGSI BANTU (FORMAT & TAMPILAN)
# ----------------------------------------------------------------------------
def num(x, d=0):
    """Format angka bergaya Indonesia (titik ribuan, koma desimal)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x, d=1):
    return f"{num(x, d)}%"


def gbp(x, d=0):
    return "£" + num(x, d)


def show_df(df, **kwargs):
    """st.dataframe yang kompatibel lintas versi Streamlit."""
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


def show_fig(fig, height=None):
    fig.update_layout(template=PLOT_TEMPLATE, margin=dict(l=10, r=10, t=55, b=10))
    if height:
        fig.update_layout(height=height)
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


def note(text, kind="note"):
    css = "note-box" if kind == "note" else "warn-box"
    st.markdown(f'<div class="{css}">{text}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# PEMUATAN & PREPROCESSING DATA
# ----------------------------------------------------------------------------
def _read_source(blob, name, sheet_mode):
    if name.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(blob), low_memory=False)
    elif sheet_mode == "all":
        sheets = pd.read_excel(io.BytesIO(blob), sheet_name=None)
        df = pd.concat(list(sheets.values()), ignore_index=True)
    else:
        df = pd.read_excel(io.BytesIO(blob), sheet_name=0)
    df = df.rename(columns=RENAME_MAP)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing)
            + ". Pastikan dataset memiliki struktur Online Retail II."
        )
    return df[REQUIRED].copy()


def _has(series, keywords):
    pattern = "|".join(re.escape(k) for k in keywords)
    return series.str.contains(pattern, regex=True, na=False)


def run_pipeline(raw):
    """Menjalankan seluruh tahap preprocessing dari notebook (versi vektorisasi)."""
    stats = {"n_raw": len(raw)}

    # 1. Missing value & duplikat pada data mentah
    stats["missing_raw"] = (
        pd.DataFrame({"Missing": raw.isnull().sum(),
                      "Persentase (%)": raw.isnull().mean() * 100})
        .sort_values("Missing", ascending=False)
        .rename_axis("Kolom").reset_index()
    )
    stats["n_dup"] = int(raw.duplicated().sum())
    df = raw.drop_duplicates().reset_index(drop=True)
    stats["n_after_dedup"] = len(df)

    # 2. Tipe data dasar
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    desc = df["Description"]
    df["Description"] = desc.where(desc.isna(), desc.astype(str))

    # 3. Pengisian Description berdasarkan modus per StockCode
    stats["n_missing_desc_raw"] = int(df["Description"].isna().sum())
    mode_map = (
        df.dropna(subset=["Description"])
        .groupby(["StockCode", "Description"]).size().reset_index(name="n")
        .sort_values(["StockCode", "n", "Description"], ascending=[True, False, True])
        .drop_duplicates("StockCode")
        .set_index("StockCode")["Description"]
    )
    df["Description"] = df["Description"].fillna(df["StockCode"].map(mode_map))
    stats["n_missing_desc_after_fill"] = int(df["Description"].isna().sum())

    # 4. Normalisasi StockCode & inkonsistensi deskripsi
    df["StockCode_Normalized"] = df["StockCode"].str.strip().str.upper()
    var = (df.dropna(subset=["Description"])
           .groupby("StockCode_Normalized")["Description"].nunique())
    incons = var[var > 1].sort_values(ascending=False)
    stats["n_incons_codes"] = int(len(incons))
    stats["incons_top"] = incons.head(30)
    detail = {}
    for code in incons.head(30).index:
        vc = df.loc[df["StockCode_Normalized"] == code, "Description"].value_counts()
        detail[code] = vc
    stats["incons_detail"] = detail

    # 5. Standardisasi format deskripsi
    std = (df["Description"].str.upper().str.strip()
           .str.replace(r"\s+", " ", regex=True)
           .str.replace(r"\s*([,/])\s*", r"\1 ", regex=True)
           .str.strip())

    # 6. Klasifikasi deskripsi (aturan akhir pada notebook)
    d = std.fillna("")
    stock_u = df["StockCode"].str.upper()
    conds = [
        stock_u.isin(["POST", "DOT", "C2"]),
        stock_u.str.startswith("GIFT_") | d.str.contains("GIFT VOUCHER", regex=False),
        _has(d, COND_KW),
        _has(d, INV_KW),
        _has(d, OPS_KW),
        stock_u.isin(OTHER_SPECIAL),
    ]
    choices = ["Shipping", "Voucher", "Condition Adjustment", "Inventory Adjustment",
               "Sales/Operational Note", "Other Special Transaction"]
    df["Description_Category"] = np.select(conds, choices, default="Product Description")

    # 7. Penyeragaman deskripsi yang aman + penandaan untuk review
    final = std.copy()
    stock_s = df["StockCode"].astype(str)
    for (code, old), new in DESCRIPTION_FIXES.items():
        final = final.mask((stock_s == code) & (final == old), new)
    df["Description_Final"] = final
    df["Description_Review"] = np.where(final.isin(REVIEW_DESCRIPTIONS),
                                        "Perlu Pemeriksaan", "Tidak Ditandai")
    df["Description_Status"] = np.where(final.isna(), "Missing - No Reference", "Available")
    stats["n_missing_desc_final"] = int(final.isna().sum())

    # 8. Indikator & kategori transaksi
    df["Is_Cancellation"] = df["Invoice"].str.startswith("C")
    df["Is_Negative_Quantity"] = df["Quantity"] < 0
    df["Is_Zero_Price"] = df["Price"] == 0
    df["Is_Negative_Price"] = df["Price"] < 0
    df["Transaction_Type"] = np.where(df["StockCode"].isin(NON_PRODUCT_CODES),
                                      "Non-Product Transaction", "Product Transaction")
    df["Transaction_Category"] = np.select(
        [
            df["Is_Cancellation"],
            (stock_u == "B") & (df["Price"] < 0),
            df["Quantity"] < 0,
            df["Price"] == 0,
            final.fillna("") == "GIVEN AWAY",
        ],
        ["Cancellation", "Financial Adjustment", "Negative Quantity / Return",
         "Zero Price Transaction", "Free / Given Away"],
        default="Normal Transaction",
    )

    # 9. Fitur waktu & nilai transaksi
    df["Transaction_Value"] = df["Quantity"] * df["Price"]
    df["Date"] = df["InvoiceDate"].dt.normalize()
    df["YearMonth"] = (df["InvoiceDate"].dt.year.astype(str) + "-"
                       + df["InvoiceDate"].dt.month.astype(str).str.zfill(2))
    df["DayName"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour

    # 10. Efisiensi memori
    for col in ["Country", "Transaction_Category", "Transaction_Type",
                "Description_Category", "Description_Review", "Description_Status"]:
        df[col] = df[col].astype("category")

    stats["n_clean"] = len(df)
    stats["missing_clean"] = (
        df.isna().sum().loc[lambda s: s > 0].sort_values(ascending=False)
        .rename_axis("Kolom").reset_index(name="Missing")
    )
    return df, stats


@st.cache_resource(show_spinner="Membaca dataset dan menjalankan pipeline preprocessing "
                                "(proses pertama dapat memakan waktu beberapa menit)…",
                   max_entries=2)
def load_clean(_src, name, size, sheet_mode):
    blob = _src.getvalue() if hasattr(_src, "getvalue") else open(_src, "rb").read()
    raw = _read_source(blob, name, sheet_mode)
    del blob
    return run_pipeline(raw)


# ----------------------------------------------------------------------------
# FUNGSI ANALISIS
# ----------------------------------------------------------------------------
def compute_rfm(sales):
    r = sales.dropna(subset=["Customer ID"])
    if r.empty or r["Customer ID"].nunique() < 5:
        return None
    snapshot = r["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (r.groupby("Customer ID")
           .agg(Last=("InvoiceDate", "max"),
                Frequency=("Invoice", "nunique"),
                Monetary=("Transaction_Value", "sum"))
           .reset_index())
    rfm["Recency"] = (snapshot - rfm["Last"]).dt.days
    rfm = rfm.drop(columns="Last")
    rfm["R_Score"] = pd.qcut(rfm["Recency"].rank(method="first"), 5,
                             labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5,
                             labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), 5,
                             labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["RFM_Score"] = (rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str)
                        + rfm["M_Score"].astype(str))
    R, F, M = rfm["R_Score"], rfm["F_Score"], rfm["M_Score"]
    rfm["Segment"] = np.select(
        [(R >= 4) & (F >= 4) & (M >= 4),
         (R >= 3) & (F >= 4),
         (R >= 4) & (F <= 2),
         (R <= 2) & (F >= 3),
         (R <= 2) & (F <= 2)],
        ["Champions", "Loyal Customers", "Recent Customers", "At Risk", "Hibernating"],
        default="Potential Loyalists",
    )
    rfm["Customer ID"] = rfm["Customer ID"].astype("int64")
    return rfm


@st.cache_data(show_spinner="Menghitung aturan asosiasi produk…", max_entries=6)
def market_basket(_sales, key, min_support, exclude_nonproduct):
    """Pairwise itemset counting berbasis matriks sparse (hasil setara notebook)."""
    b = _sales[_sales["Customer ID"].notna() & (_sales["Quantity"] > 0)
               & _sales["Description_Final"].notna()]
    if exclude_nonproduct:
        b = b[~b["StockCode_Normalized"].isin(NON_PRODUCT_ANALYSIS)]
    if b.empty:
        return pd.DataFrame(), 0, 0
    inv_codes, _ = pd.factorize(b["Invoice"])
    prod_codes, prod_names = pd.factorize(b["Description_Final"])
    pairs = pd.DataFrame({"i": inv_codes, "p": prod_codes}).drop_duplicates()
    n_inv = int(pairs["i"].nunique())
    item_count = pairs.groupby("p").size()
    min_count = int(np.ceil(min_support * n_inv - 1e-9))
    keep = item_count[item_count >= max(min_count, 1)].index.to_numpy()
    if len(keep) < 2:
        return pd.DataFrame(), n_inv, int(len(keep))
    pairs = pairs[pairs["p"].isin(keep)]
    inv_map = {v: k for k, v in enumerate(np.sort(pairs["i"].unique()))}
    item_map = {v: k for k, v in enumerate(keep)}
    rows = pairs["i"].map(inv_map).to_numpy()
    cols = pairs["p"].map(item_map).to_numpy()
    X = sparse.csr_matrix((np.ones(len(pairs), dtype=np.int32), (rows, cols)),
                          shape=(len(inv_map), len(keep)))
    co = sparse.triu((X.T @ X).tocsr(), k=1).tocoo()
    mask = co.data >= max(min_count, 1)
    a, c, cnt = co.row[mask], co.col[mask], co.data[mask]
    counts = item_count.loc[keep].to_numpy()
    names = np.asarray(prod_names)[keep]
    sup = cnt / n_inv
    rules = pd.concat([
        pd.DataFrame({"Antecedent": names[a], "Consequent": names[c], "Count": cnt,
                      "Support": sup, "Confidence": cnt / counts[a],
                      "Lift": (cnt / counts[a]) / (counts[c] / n_inv)}),
        pd.DataFrame({"Antecedent": names[c], "Consequent": names[a], "Count": cnt,
                      "Support": sup, "Confidence": cnt / counts[c],
                      "Lift": (cnt / counts[c]) / (counts[a] / n_inv)}),
    ], ignore_index=True)
    return rules, n_inv, int(len(keep))


def categorize_names(names):
    upper = pd.Series(names).astype(str).str.upper()
    conds, choices = [], []
    for label, kws in CATEGORY_RULES:
        conds.append(_has(upper, kws))
        choices.append(label)
    return pd.Series(np.select(conds, choices, default="Others"), index=names)


def last_month_is_partial(sales):
    if sales.empty:
        return False, None
    last = sales["InvoiceDate"].max()
    return last.day < last.days_in_month, last


# ----------------------------------------------------------------------------
# HALAMAN
# ----------------------------------------------------------------------------
def page_ringkasan(data, stats, sales):
    st.title("🛒 Dashboard Analitik Online Retail II")
    st.caption("Ringkasan hasil analisis transaksi ritel: kualitas data, tren revenue, "
               "performa produk, segmentasi pelanggan, dan pola pembelian bersama. "
               "Nilai moneter mengikuti satuan dataset (GBP).")

    c = st.columns(4)
    c[0].metric("Baris data mentah", num(stats["n_raw"]))
    c[1].metric("Baris setelah cleaning", num(stats["n_clean"]),
                delta=f"-{num(stats['n_raw'] - stats['n_clean'])} duplikat", delta_color="off")
    c[2].metric("Invoice unik", num(data["Invoice"].nunique()))
    c[3].metric("Pelanggan unik", num(data["Customer ID"].nunique()))

    inv_n = sales["Invoice"].nunique()
    total_rev = sales["Transaction_Value"].sum()
    c = st.columns(4)
    c[0].metric("Total revenue (transaksi normal)", gbp(total_rev))
    c[1].metric("Rata-rata revenue per invoice", gbp(total_rev / inv_n if inv_n else np.nan, 2))
    c[2].metric("Produk unik (StockCode)", num(data["StockCode_Normalized"].nunique()))
    c[3].metric("Negara", num(data["Country"].nunique()))

    st.caption(f"Rentang data: **{data['InvoiceDate'].min():%d %b %Y}** s.d. "
               f"**{data['InvoiceDate'].max():%d %b %Y}**")

    st.subheader("Temuan utama")
    findings = []
    if not sales.empty:
        monthly = sales.groupby("YearMonth")["Transaction_Value"].sum()
        partial, last = last_month_is_partial(sales)
        base = monthly.iloc[:-1] if partial and len(monthly) > 1 else monthly
        findings.append(f"**Revenue tertinggi** terjadi pada **{base.idxmax()}** sebesar "
                        f"{gbp(base.max())}; terendah pada **{base.idxmin()}** sebesar {gbp(base.min())}.")
        if partial:
            findings.append(f"Bulan terakhir ({monthly.index[-1]}) hanya tercatat sampai "
                            f"{last:%d %b %Y}, sehingga **tidak layak dibandingkan langsung** dengan bulan lengkap.")
        phys = (sales[~sales["StockCode_Normalized"].isin(NON_PRODUCT_ANALYSIS)]
                .groupby("Description_Final")["Transaction_Value"].sum())
        if not phys.empty:
            findings.append(f"**Produk fisik dengan revenue terbesar**: {phys.idxmax()} ({gbp(phys.max())}).")
        by_day = sales.groupby("DayName")["Invoice"].nunique()
        if not by_day.empty:
            d = by_day.idxmax()
            findings.append(f"**Hari tersibuk** berdasarkan jumlah invoice: **{DAY_LABEL_ID.get(d, d)}** "
                            f"({num(by_day.max())} invoice).")
        rfm = compute_rfm(sales)
        if rfm is not None:
            seg = rfm.groupby("Segment")["Monetary"].sum()
            top = seg.idxmax()
            n_top = int((rfm["Segment"] == top).sum())
            findings.append(f"**Segmen pelanggan paling bernilai**: {top} — {num(n_top)} pelanggan "
                            f"({pct(n_top / len(rfm) * 100)}) menyumbang {pct(seg.max() / seg.sum() * 100)} revenue pelanggan teridentifikasi.")
    cat_share = data["Transaction_Category"].value_counts(normalize=True) * 100
    findings.append(f"**{pct(100 - cat_share.get('Normal Transaction', 0))}** baris bukan transaksi normal "
                    f"(pembatalan, retur, harga nol, atau penyesuaian) dan dipisahkan dari analisis penjualan.")
    miss_cust = data["Customer ID"].isna().mean() * 100
    findings.append(f"**{pct(miss_cust)}** baris tidak memiliki Customer ID — analisis RFM hanya mencakup pelanggan teridentifikasi.")
    for f in findings:
        st.markdown(f"- {f}")

    with st.expander("Ringkasan tahapan preprocessing", expanded=False):
        steps = pd.DataFrame([
            ["Menghapus baris duplikat penuh", f"{num(stats['n_dup'])} baris dihapus"],
            ["Mengisi Description kosong dari modus per StockCode",
             f"{num(stats['n_missing_desc_raw'] - stats['n_missing_desc_after_fill'])} baris terisi; "
             f"{num(stats['n_missing_desc_after_fill'])} tetap kosong (tanpa referensi)"],
            ["Normalisasi StockCode (huruf besar, tanpa spasi tepi)",
             f"{num(stats['n_incons_codes'])} kode memiliki >1 variasi deskripsi"],
            ["Standardisasi format deskripsi (kapital, spasi, tanda baca)", "Kolom Description_Final"],
            ["Klasifikasi deskripsi (produk, ongkir, voucher, penyesuaian, catatan operasional)",
             "Kolom Description_Category"],
            ["Klasifikasi transaksi (normal, cancellation, retur, harga nol, penyesuaian finansial)",
             "Kolom Transaction_Category"],
            ["Fitur turunan: Transaction_Value, YearMonth, DayName, Hour", "Siap untuk analisis"],
        ], columns=["Tahap", "Keterangan"])
        show_df(steps)


def page_kualitas(data, stats):
    st.title("🧹 Kualitas & Cleaning Data")
    tabs = st.tabs(["Missing & duplikat", "Quantity & Price", "Deskripsi produk",
                    "Klasifikasi transaksi", "Sebelum vs sesudah"])

    with tabs[0]:
        c = st.columns(3)
        c[0].metric("Baris duplikat", num(stats["n_dup"]))
        c[1].metric("Persentase duplikat", pct(stats["n_dup"] / stats["n_raw"] * 100, 2))
        c[2].metric("Baris setelah dedup", num(stats["n_after_dedup"]))
        st.markdown("**Missing value pada data mentah**")
        show_df(stats["missing_raw"].round(3))
        st.markdown("**Missing value setelah preprocessing**")
        if stats["missing_clean"].empty:
            st.success("Tidak ada missing value tersisa.")
        else:
            fig = px.bar(stats["missing_clean"], x="Missing", y="Kolom", orientation="h",
                         title="Missing values setelah preprocessing",
                         color_discrete_sequence=[COLOR_MAIN])
            fig.update_yaxes(categoryorder="total ascending")
            show_fig(fig, 320)
        note(f"Description yang masih kosong sebanyak <b>{num(stats['n_missing_desc_final'])}</b> baris "
             f"({pct(stats['n_missing_desc_final'] / stats['n_clean'] * 100, 3)}) sengaja dibiarkan karena tidak ada "
             "referensi objektif per StockCode. Customer ID yang kosong membatasi analisis perilaku pelanggan, "
             "tetapi tidak menghalangi analisis transaksi secara umum.")

    with tabs[1]:
        c = st.columns(5)
        c[0].metric("Quantity negatif", num((data["Quantity"] < 0).sum()))
        c[1].metric("Quantity nol", num((data["Quantity"] == 0).sum()))
        c[2].metric("Price negatif", num(data["Is_Negative_Price"].sum()))
        c[3].metric("Price nol", num(data["Is_Zero_Price"].sum()))
        c[4].metric("Invoice cancellation", num(data["Is_Cancellation"].sum()))

        st.markdown("**Hubungan invoice cancellation dengan Quantity negatif**")
        ct = pd.crosstab(data["Is_Cancellation"], data["Is_Negative_Quantity"], margins=True)
        ct.index = [{False: "Invoice Normal", True: "Invoice Cancellation"}.get(i, "Total") for i in ct.index]
        ct.columns = [{False: "Quantity Positif", True: "Quantity Negatif"}.get(i, "Total") for i in ct.columns]
        st.dataframe(ct.map(num) if hasattr(ct, "map") else ct.applymap(num))
        note("Quantity negatif <b>tidak selalu</b> berarti invoice cancellation, sehingga keduanya dipertahankan "
             "sebagai indikator yang terpisah.")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Transaksi dengan Price negatif**")
            neg = data.loc[data["Price"] < 0, ["Invoice", "StockCode", "Description_Final",
                                                "Quantity", "Price", "InvoiceDate", "Country"]]
            if neg.empty:
                st.info("Tidak ada Price negatif.")
            else:
                show_df(neg)
        with col2:
            st.markdown("**Produk dengan Price nol (teratas)**")
            zp = (data[data["Is_Zero_Price"]]
                  .groupby(["StockCode", "Description_Final"], observed=True)
                  .agg(Jumlah_Baris=("Invoice", "size"), Total_Quantity=("Quantity", "sum"),
                       Jumlah_Cancellation=("Is_Cancellation", "sum"))
                  .reset_index().sort_values("Jumlah_Baris", ascending=False).head(20))
            show_df(zp)

        st.markdown("**Distribusi Quantity dan Price (transaksi normal)**")
        clip = st.checkbox("Potong pada persentil ke-99 agar distribusi terbaca", value=True)
        normal = data[data["Transaction_Category"] == "Normal Transaction"]
        c1, c2 = st.columns(2)
        for col, widget in zip(["Quantity", "Price"], [c1, c2]):
            s = normal[col]
            if clip:
                s = s[s <= s.quantile(0.99)]
            fig = px.histogram(s, x=col, nbins=50, title=f"Distribusi {col}",
                               color_discrete_sequence=[COLOR_MAIN])
            with widget:
                show_fig(fig, 340)

    with tabs[2]:
        c = st.columns(3)
        c[0].metric("StockCode dengan >1 deskripsi", num(stats["n_incons_codes"]))
        c[1].metric("Description kosong (final)", num(stats["n_missing_desc_final"]))
        c[2].metric("Ditandai perlu pemeriksaan", num((data["Description_Review"] == "Perlu Pemeriksaan").sum()))

        st.markdown("**Distribusi kategori deskripsi**")
        dc = (data["Description_Category"].value_counts().rename_axis("Kategori")
              .reset_index(name="Jumlah_Baris"))
        dc["Persentase"] = (dc["Jumlah_Baris"] / len(data) * 100).round(3)
        c1, c2 = st.columns([1, 1])
        with c1:
            show_df(dc)
        with c2:
            fig = px.bar(dc[dc["Kategori"] != "Product Description"], x="Jumlah_Baris", y="Kategori",
                         orientation="h", title="Kategori non-produk",
                         color_discrete_sequence=[COLOR_MAIN])
            fig.update_yaxes(categoryorder="total ascending")
            show_fig(fig, 330)

        st.markdown("**Variasi deskripsi per StockCode**")
        top = stats["incons_top"]
        if len(top):
            code = st.selectbox("Pilih StockCode (diurutkan berdasarkan jumlah variasi)",
                                list(top.index),
                                format_func=lambda c: f"{c} — {int(top[c])} variasi")
            vc = stats["incons_detail"][code].rename_axis("Description").reset_index(name="Jumlah_Baris")
            show_df(vc)
        note("Description <b>tidak cocok dijadikan kunci produk</b>. Analisis produk memakai StockCode "
             "ternormalisasi; deskripsi asli dipertahankan sebagai informasi audit, sedangkan "
             "<code>Description_Final</code> dipakai untuk penamaan produk.")

        with st.expander("Penyeragaman deskripsi yang diterapkan"):
            fx = pd.DataFrame([[k[0], k[1], v] for k, v in DESCRIPTION_FIXES.items()],
                              columns=["StockCode", "Deskripsi lama", "Deskripsi baru"])
            show_df(fx)

    with tabs[3]:
        tc = (data["Transaction_Category"].value_counts().rename_axis("Kategori")
              .reset_index(name="Jumlah_Baris"))
        tc["Persentase"] = (tc["Jumlah_Baris"] / len(data) * 100).round(2)
        c1, c2 = st.columns([1, 1.3])
        with c1:
            show_df(tc)
        with c2:
            fig = px.bar(tc, x="Jumlah_Baris", y="Kategori", orientation="h",
                         title="Distribusi kategori transaksi", color_discrete_sequence=[COLOR_MAIN])
            fig.update_yaxes(categoryorder="total ascending")
            show_fig(fig, 360)
        note("Analisis penjualan (revenue, produk, RFM, basket) hanya memakai kategori "
             "<b>Normal Transaction</b>. Urutan klasifikasi: Cancellation → Financial Adjustment → "
             "Negative Quantity/Return → Zero Price → Given Away → Normal.")

    with tabs[4]:
        cmp = pd.DataFrame({"Tahap": ["Sebelum cleaning", "Setelah cleaning"],
                            "Jumlah baris": [stats["n_raw"], stats["n_clean"]]})
        fig = px.bar(cmp, x="Tahap", y="Jumlah baris", text="Jumlah baris",
                     title="Perbandingan jumlah data sebelum dan sesudah cleaning",
                     color_discrete_sequence=[COLOR_MAIN])
        fig.update_traces(texttemplate="%{text:,}", textposition="outside")
        show_fig(fig, 420)


def page_waktu(data, mask, sales):
    st.title("🕒 Pola Transaksi Berdasarkan Waktu")
    if sales.empty:
        st.warning("Tidak ada transaksi normal pada filter yang dipilih.")
        return
    tabs = st.tabs(["Per bulan", "Per hari", "Per jam", "Audit akhir pekan"])

    with tabs[0]:
        monthly = sales.groupby("YearMonth")["Invoice"].nunique().reset_index(name="Jumlah Invoice")
        fig = px.line(monthly, x="YearMonth", y="Jumlah Invoice", markers=True,
                      title="Jumlah invoice normal per bulan")
        fig.update_xaxes(title="Bulan", tickangle=-45)
        partial, last = last_month_is_partial(sales)
        if partial:
            fig.add_annotation(x=monthly["YearMonth"].iloc[-1], y=monthly["Jumlah Invoice"].iloc[-1],
                               text=f"Data sampai {last:%d %b}", showarrow=True, arrowhead=2, ay=-40)
        show_fig(fig, 420)

    with tabs[1]:
        daily = (sales.groupby("DayName")["Invoice"].nunique()
                 .reindex(DAY_ORDER).fillna(0).astype(int).reset_index(name="Jumlah Invoice"))
        daily["Hari"] = daily["DayName"].map(DAY_LABEL_ID)
        fig = px.bar(daily, x="Hari", y="Jumlah Invoice", text="Jumlah Invoice",
                     title="Jumlah invoice normal berdasarkan hari",
                     color_discrete_sequence=[COLOR_MAIN])
        fig.update_traces(texttemplate="%{text:,}", textposition="outside")
        show_fig(fig, 420)
        peak = daily.loc[daily["Jumlah Invoice"].idxmax()]
        note(f"Aktivitas invoice memuncak pada hari <b>{peak['Hari']}</b> ({num(peak['Jumlah Invoice'])} invoice). "
             "Pola hari kerja yang dominan umumnya selaras dengan ritme bisnis B2B / transaksi kantoran.")

    with tabs[2]:
        hourly = sales.groupby("Hour")["Invoice"].nunique().reset_index(name="Jumlah Invoice")
        fig = px.bar(hourly, x="Hour", y="Jumlah Invoice", title="Jumlah invoice normal per jam",
                     color_discrete_sequence=[COLOR_MAIN])
        fig.update_xaxes(title="Jam", dtick=1)
        show_fig(fig, 400)

    with tabs[3]:
        flt = data.loc[mask, ["Date", "DayName", "Transaction_Category", "Invoice"]]
        active = (flt.groupby("DayName")["Date"].nunique()
                  .reindex(DAY_ORDER).fillna(0).astype(int).reset_index(name="Jumlah tanggal aktif"))
        active["Hari"] = active["DayName"].map(DAY_LABEL_ID)
        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.markdown("**Jumlah tanggal berbeda yang tercatat per hari**")
            show_df(active[["Hari", "Jumlah tanggal aktif"]])
        with c2:
            wk = sales[sales["DayName"].isin(["Saturday", "Sunday"])]
            if wk.empty:
                st.info("Tidak ada transaksi akhir pekan pada filter ini.")
            else:
                wh = wk.groupby(["DayName", "Hour"])["Invoice"].nunique().reset_index(name="Jumlah Invoice")
                wh["Hari"] = wh["DayName"].map(DAY_LABEL_ID)
                fig = px.line(wh, x="Hour", y="Jumlah Invoice", color="Hari", markers=True,
                              title="Distribusi invoice akhir pekan berdasarkan jam")
                fig.update_xaxes(dtick=1, title="Jam")
                show_fig(fig, 340)
        sat = active.loc[active["DayName"] == "Saturday", "Jumlah tanggal aktif"].iloc[0]
        sun = active.loc[active["DayName"] == "Sunday", "Jumlah tanggal aktif"].iloc[0]
        note(f"Transaksi Minggu tercatat pada <b>{num(sun)}</b> tanggal berbeda, sedangkan Sabtu hanya pada "
             f"<b>{num(sat)}</b> tanggal. Rendahnya aktivitas Sabtu bukan akibat proses cleaning; kemungkinan "
             "berkaitan dengan jadwal operasional atau mekanisme pencatatan, dan perlu dikonfirmasi dengan "
             "pemilik data sebelum ditarik kesimpulan.", kind="warn")
        cat = (flt[flt["DayName"].isin(["Saturday", "Sunday"])]
               .groupby(["DayName", "Transaction_Category"], observed=True)["Invoice"].nunique()
               .reset_index(name="Jumlah Invoice"))
        cat["Hari"] = cat["DayName"].map(DAY_LABEL_ID)
        with st.expander("Komposisi kategori transaksi pada akhir pekan"):
            show_df(cat[["Hari", "Transaction_Category", "Jumlah Invoice"]])


def page_revenue(sales):
    st.title("💰 Analisis Revenue")
    if sales.empty:
        st.warning("Tidak ada transaksi normal pada filter yang dipilih.")
        return
    rev = sales["Transaction_Value"]
    inv_rev = sales.groupby("Invoice")["Transaction_Value"].sum()
    c = st.columns(3)
    c[0].metric("Total revenue", gbp(rev.sum()))
    c[1].metric("Rata-rata revenue per invoice", gbp(inv_rev.mean(), 2))
    c[2].metric("Jumlah invoice", num(sales["Invoice"].nunique()))

    monthly = sales.groupby("YearMonth")["Transaction_Value"].sum().reset_index(name="Revenue")
    monthly["MoM_Growth"] = monthly["Revenue"].pct_change() * 100
    partial, last = last_month_is_partial(sales)

    tabs = st.tabs(["Tren bulanan", "Pertumbuhan (MoM)", "Revenue driver"])
    with tabs[0]:
        fig = px.line(monthly, x="YearMonth", y="Revenue", markers=True, title="Tren revenue bulanan")
        fig.update_xaxes(title="Bulan", tickangle=-45)
        if partial:
            fig.add_annotation(x=monthly["YearMonth"].iloc[-1], y=monthly["Revenue"].iloc[-1],
                               text=f"Bulan belum lengkap (sampai {last:%d %b})",
                               showarrow=True, arrowhead=2, ay=-45)
        show_fig(fig, 430)
        full = monthly.iloc[:-1] if partial and len(monthly) > 1 else monthly
        c1, c2 = st.columns(2)
        c1.metric("Revenue tertinggi (bulan lengkap)", gbp(full["Revenue"].max()),
                  delta=full.loc[full["Revenue"].idxmax(), "YearMonth"], delta_color="off")
        c2.metric("Revenue terendah (bulan lengkap)", gbp(full["Revenue"].min()),
                  delta=full.loc[full["Revenue"].idxmin(), "YearMonth"], delta_color="off")
        if partial:
            note(f"Bulan terakhir hanya mencakup data sampai <b>{last:%d %b %Y}</b>. Penurunan pada bulan tersebut "
                 "tidak boleh langsung dianggap penurunan kinerja; gunakan perbandingan periode yang setara.",
                 kind="warn")
        show_df(monthly.assign(Revenue=monthly["Revenue"].round(2),
                               MoM_Growth=monthly["MoM_Growth"].round(2)))

    with tabs[1]:
        g = monthly.dropna(subset=["MoM_Growth"]).copy()
        g["Arah"] = np.where(g["MoM_Growth"] >= 0, "Naik", "Turun")
        fig = px.bar(g, x="YearMonth", y="MoM_Growth", color="Arah",
                     color_discrete_map={"Naik": "#54A24B", "Turun": "#E45756"},
                     title="Pertumbuhan revenue bulanan (MoM, %)")
        fig.update_xaxes(title="Bulan", tickangle=-45)
        fig.update_yaxes(title="Pertumbuhan (%)")
        show_fig(fig, 420)
        if not g.empty:
            best = g.loc[g["MoM_Growth"].idxmax()]
            st.markdown(f"Pertumbuhan tertinggi terjadi pada **{best['YearMonth']}** sebesar **{pct(best['MoM_Growth'], 2)}**.")

    with tabs[2]:
        drv = (sales.groupby("YearMonth")
               .agg(Total_Revenue=("Transaction_Value", "sum"), Total_Invoice=("Invoice", "nunique"),
                    Total_Customer=("Customer ID", "nunique"))
               .reset_index())
        drv["Avg_Revenue_Per_Invoice"] = drv["Total_Revenue"] / drv["Total_Invoice"]
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                            subplot_titles=("Jumlah invoice", "Jumlah pelanggan unik",
                                            "Rata-rata revenue per invoice"))
        for i, col in enumerate(["Total_Invoice", "Total_Customer", "Avg_Revenue_Per_Invoice"], start=1):
            fig.add_trace(go.Scatter(x=drv["YearMonth"], y=drv[col], mode="lines+markers",
                                     line=dict(color=COLOR_MAIN), showlegend=False), row=i, col=1)
        fig.update_xaxes(tickangle=-45, row=3, col=1)
        fig.update_layout(title="Analisis revenue driver bulanan")
        show_fig(fig, 760)
        note("Kenaikan revenue dapat didorong oleh tiga faktor: bertambahnya <b>jumlah invoice</b>, "
             "bertambahnya <b>pelanggan unik</b>, atau naiknya <b>nilai per invoice</b>. "
             "Bandingkan ketiga grafik untuk mengetahui faktor yang paling berperan pada periode tertentu.")
        show_df(drv.round(2))


def page_produk(sales):
    st.title("📦 Performa Produk")
    if sales.empty:
        st.warning("Tidak ada transaksi normal pada filter yang dipilih.")
        return
    c1, c2 = st.columns([1, 2])
    with c1:
        top_n = st.slider("Jumlah produk teratas", 5, 30, 10)
    with c2:
        excl = st.checkbox("Pisahkan kode non-produk (MANUAL, POSTAGE, DOTCOM POSTAGE, dll.) dari analisis produk",
                           value=True)
    perf = (sales.groupby(["StockCode", "Description_Final"])
            .agg(Total_Quantity=("Quantity", "sum"), Total_Revenue=("Transaction_Value", "sum"),
                 Total_Invoice=("Invoice", "nunique")).reset_index())
    if excl:
        perf = perf[~perf["StockCode"].str.upper().isin(NON_PRODUCT_ANALYSIS)]
    if not excl:
        note("Kode seperti <b>M (MANUAL)</b>, <b>POST</b>, dan <b>DOT</b> bukan produk fisik. Jika disertakan, "
             "mereka dapat mendominasi revenue dan mengaburkan produk yang benar-benar mendorong penjualan.",
             kind="warn")

    tabs = st.tabs(["Top produk", "Kategori produk", "Tabel lengkap"])
    with tabs[0]:
        top_rev = perf.nlargest(top_n, "Total_Revenue")
        top_qty = perf.nlargest(top_n, "Total_Quantity")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(top_rev, x="Total_Revenue", y="Description_Final", orientation="h",
                         title=f"Top {top_n} produk berdasarkan revenue",
                         color_discrete_sequence=[COLOR_MAIN])
            fig.update_yaxes(categoryorder="total ascending", title="")
            fig.update_xaxes(title="Total revenue")
            show_fig(fig, 480)
        with c2:
            fig = px.bar(top_qty, x="Total_Quantity", y="Description_Final", orientation="h",
                         title=f"Top {top_n} produk berdasarkan kuantitas",
                         color_discrete_sequence=["#F58518"])
            fig.update_yaxes(categoryorder="total ascending", title="")
            fig.update_xaxes(title="Total kuantitas")
            show_fig(fig, 480)
        both = set(top_rev["StockCode"]) & set(top_qty["StockCode"])
        st.markdown(f"**{len(both)}** dari {top_n} produk muncul pada kedua peringkat. Produk yang hanya kuat di "
                    "salah satu peringkat menunjukkan perbedaan antara produk **bernilai tinggi** dan produk **bervolume tinggi**.")
        show_df(top_rev.round(2))

    with tabs[1]:
        st.caption("Klasifikasi berbasis kata kunci pada nama produk. Kategori bersifat indikatif dan tidak "
                   "mencakup seluruh produk (kategori Others masih luas).")
        uniq = sales["Description_Final"].dropna().unique()
        cat_map = categorize_names(list(uniq))
        s = sales.assign(Product_Category=sales["Description_Final"].map(cat_map).fillna("Others"))
        if excl:
            s = s[~s["StockCode_Normalized"].isin(NON_PRODUCT_ANALYSIS)]
        cp = (s.groupby("Product_Category")
              .agg(Total_Revenue=("Transaction_Value", "sum"), Total_Quantity=("Quantity", "sum"),
                   Total_Invoice=("Invoice", "nunique"))
              .sort_values("Total_Revenue", ascending=False).reset_index())
        c1, c2 = st.columns([1, 1])
        with c1:
            fig = px.pie(cp, names="Product_Category", values="Total_Revenue", hole=0.45,
                         title="Kontribusi revenue per kategori")
            show_fig(fig, 400)
        with c2:
            show_df(cp.round(2))
        others_share = cp.loc[cp["Product_Category"] == "Others", "Total_Revenue"].sum() / cp["Total_Revenue"].sum() * 100
        note(f"Kategori <b>Others</b> menampung {pct(others_share)} revenue, sehingga klasifikasi kata kunci perlu "
             "diperluas (misalnya Home Accessories, Lighting, Storage, Toys) bila analisis kategori ingin diperdalam.")
        with st.expander("Produk teratas pada kategori Others"):
            oth = (s[s["Product_Category"] == "Others"].groupby("Description_Final")
                   .agg(Total_Revenue=("Transaction_Value", "sum"), Total_Quantity=("Quantity", "sum"))
                   .sort_values("Total_Revenue", ascending=False).head(30).reset_index())
            show_df(oth.round(2))

    with tabs[2]:
        q = st.text_input("Cari nama produk atau StockCode")
        t = perf.sort_values("Total_Revenue", ascending=False)
        if q:
            t = t[t["Description_Final"].fillna("").str.contains(q, case=False, regex=False)
                  | t["StockCode"].str.contains(q, case=False, regex=False)]
        show_df(t.round(2), height=520)


def page_rfm(sales):
    st.title("👥 Segmentasi Pelanggan (RFM)")
    rfm = compute_rfm(sales)
    if rfm is None:
        st.warning("Data pelanggan teridentifikasi tidak cukup untuk analisis RFM pada filter yang dipilih.")
        return
    st.caption("Recency = hari sejak transaksi terakhir (relatif terhadap tanggal terakhir data + 1 hari), "
               "Frequency = jumlah invoice unik, Monetary = total revenue. Skor 1–5 berdasarkan kuintil.")
    c = st.columns(4)
    c[0].metric("Pelanggan dianalisis", num(len(rfm)))
    c[1].metric("Median Recency (hari)", num(rfm["Recency"].median()))
    c[2].metric("Median Frequency", num(rfm["Frequency"].median(), 1))
    c[3].metric("Median Monetary", gbp(rfm["Monetary"].median()))

    seg = (rfm.groupby("Segment")
           .agg(Total_Customer=("Customer ID", "count"), Total_Revenue=("Monetary", "sum"),
                Avg_Recency=("Recency", "mean"), Avg_Frequency=("Frequency", "mean"),
                Avg_Monetary=("Monetary", "mean"))
           .sort_values("Total_Revenue", ascending=False).reset_index())
    seg["% Pelanggan"] = seg["Total_Customer"] / seg["Total_Customer"].sum() * 100
    seg["% Revenue"] = seg["Total_Revenue"] / seg["Total_Revenue"].sum() * 100

    tabs = st.tabs(["Ringkasan segmen", "Sebaran pelanggan", "Strategi", "Data pelanggan"])
    with tabs[0]:
        show_df(seg.round(2))
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(seg, x="Total_Customer", y="Segment", orientation="h",
                         title="Jumlah pelanggan per segmen", color_discrete_sequence=[COLOR_MAIN])
            fig.update_yaxes(categoryorder="total ascending", title="")
            show_fig(fig, 380)
        with c2:
            fig = px.bar(seg, x="Total_Revenue", y="Segment", orientation="h",
                         title="Revenue per segmen", color_discrete_sequence=["#F58518"])
            fig.update_yaxes(categoryorder="total ascending", title="")
            show_fig(fig, 380)
        top = seg.iloc[0]
        note(f"Segmen <b>{top['Segment']}</b> menyumbang {pct(top['% Revenue'])} revenue dari "
             f"{pct(top['% Pelanggan'])} pelanggan.")

    with tabs[1]:
        sample = rfm.sample(min(len(rfm), 5000), random_state=42)
        fig = px.scatter(sample, x="Recency", y="Monetary", color="Segment", log_y=True, opacity=0.65,
                         hover_data=["Customer ID", "Frequency"],
                         title="Recency vs Monetary (sampel hingga 5.000 pelanggan, sumbu Y logaritmik)")
        show_fig(fig, 480)
        heat = rfm.pivot_table(index="R_Score", columns="F_Score", values="Customer ID", aggfunc="count").fillna(0)
        fig = px.imshow(heat.sort_index(ascending=False), text_auto=True, aspect="auto",
                        color_continuous_scale="Blues",
                        labels=dict(x="F score", y="R score", color="Pelanggan"),
                        title="Jumlah pelanggan menurut skor R dan F")
        show_fig(fig, 420)

    with tabs[2]:
        strat = pd.DataFrame({"Segment": list(SEGMENT_STRATEGY.keys()),
                              "Rekomendasi tindakan": list(SEGMENT_STRATEGY.values())})
        strat = strat.merge(seg[["Segment", "Total_Customer", "% Revenue"]], on="Segment", how="left").round(1)
        show_df(strat)

    with tabs[3]:
        pick = st.multiselect("Filter segmen", sorted(rfm["Segment"].unique()))
        view = rfm if not pick else rfm[rfm["Segment"].isin(pick)]
        show_df(view.sort_values("Monetary", ascending=False).round(2), height=420)
        st.download_button("⬇️ Unduh data RFM (CSV)", view.to_csv(index=False).encode("utf-8"),
                           file_name="rfm_pelanggan.csv", mime="text/csv")


def page_basket(sales):
    st.title("🧺 Market Basket Analysis")
    st.caption("Mencari produk yang sering dibeli bersamaan dalam satu invoice (pairwise itemset). "
               "Dasar untuk strategi bundling dan cross-selling.")
    if sales.empty:
        st.warning("Tidak ada transaksi normal pada filter yang dipilih.")
        return

    with st.form("basket_params"):
        c1, c2, c3, c4 = st.columns(4)
        min_support = c1.slider("Minimum support (%)", 0.2, 5.0, 1.0, 0.1) / 100
        min_conf = c2.slider("Minimum confidence (%)", 10, 95, 50, 5) / 100
        min_lift = c3.slider("Minimum lift", 1.0, 20.0, 1.0, 0.5)
        excl = c4.checkbox("Kecualikan kode non-produk", value=False,
                           help="Mengeluarkan POSTAGE, MANUAL, dll. dari keranjang belanja.")
        st.form_submit_button("Terapkan parameter")

    key = (str(sales["InvoiceDate"].min()), str(sales["InvoiceDate"].max()),
           len(sales), round(float(sales["Transaction_Value"].sum()), 2))
    rules, n_inv, n_items = market_basket(sales, key, round(min_support, 5), excl)
    if rules is None or len(rules) == 0:
        st.warning("Tidak ada pasangan produk yang memenuhi minimum support. Turunkan nilai support.")
        return

    strong = rules[(rules["Confidence"] >= min_conf) & (rules["Lift"] > min_lift - 1e-9)
                   & (rules["Lift"] > 1)].copy()
    strong = strong.sort_values(["Lift", "Confidence"], ascending=False)

    c = st.columns(4)
    c[0].metric("Invoice dianalisis", num(n_inv))
    c[1].metric("Produk memenuhi support", num(n_items))
    c[2].metric("Pasangan frekuen (arah)", num(len(rules)))
    c[3].metric("Aturan kuat", num(len(strong)))
    if strong.empty:
        st.info("Tidak ada aturan yang memenuhi ambang confidence dan lift. Longgarkan parameter.")
        return

    pair = strong.copy()
    pair["pair"] = [tuple(sorted(x)) for x in zip(pair["Antecedent"], pair["Consequent"])]
    uniq = pair.drop_duplicates("pair").drop(columns="pair").reset_index(drop=True)
    uniq.insert(0, "Rank", range(1, len(uniq) + 1))
    uniq = uniq.rename(columns={"Count": "Transaction Count"})

    tabs = st.tabs(["Aturan teratas", "Visualisasi", "Rekomendasi per produk", "Produk paling sering terlibat"])
    with tabs[0]:
        st.markdown("**Pasangan produk unik, diurutkan berdasarkan lift**")
        show_df(uniq[["Rank", "Antecedent", "Consequent", "Transaction Count", "Support", "Confidence", "Lift"]]
                .head(50).round(4), height=460)
        top = uniq.iloc[0]
        note(f"Pasangan dengan lift tertinggi: <b>{top['Antecedent']}</b> dan <b>{top['Consequent']}</b> "
             f"(lift {num(top['Lift'], 2)}, confidence {pct(top['Confidence'] * 100)}, "
             f"{num(top['Transaction Count'])} invoice). Lift &gt; 1 berarti produk dibeli bersama lebih sering "
             "daripada yang diharapkan jika saling bebas. Pertimbangkan juga jumlah transaksi aktual dan "
             "ketersediaan stok sebelum menyusun paket bundling.")
        st.download_button("⬇️ Unduh aturan asosiasi (CSV)", uniq.to_csv(index=False).encode("utf-8"),
                           file_name="aturan_asosiasi.csv", mime="text/csv")

    with tabs[1]:
        n_show = st.slider("Jumlah aturan pada grafik", 5, 30, 10)
        t = uniq.head(n_show).copy()
        t["Pasangan"] = t["Antecedent"].str.slice(0, 32) + " + " + t["Consequent"].str.slice(0, 32)
        fig = px.bar(t, x="Lift", y="Pasangan", orientation="h", title=f"Top {n_show} pasangan produk berdasarkan lift",
                     color="Confidence", color_continuous_scale="Blues")
        fig.update_yaxes(categoryorder="total ascending", title="")
        show_fig(fig, max(380, 32 * n_show + 120))
        samp = strong.sample(min(len(strong), 3000), random_state=1)
        fig = px.scatter(samp, x="Support", y="Confidence", color="Lift", color_continuous_scale="Viridis",
                         hover_data=["Antecedent", "Consequent"],
                         title="Association rules: support vs confidence (warna = lift)")
        show_fig(fig, 440)
        fig = px.scatter(uniq.head(60), x="Confidence", y="Lift", size="Support",
                         hover_data=["Antecedent", "Consequent", "Transaction Count"],
                         title="Confidence vs lift (ukuran gelembung = support)",
                         color_discrete_sequence=[COLOR_MAIN])
        show_fig(fig, 440)

    with tabs[2]:
        prod = st.selectbox("Pilih produk", sorted(strong["Antecedent"].unique()))
        rec = strong[strong["Antecedent"] == prod][["Consequent", "Count", "Support", "Confidence", "Lift"]]
        rec = rec.rename(columns={"Consequent": "Produk yang disarankan", "Count": "Transaction Count"})
        show_df(rec.sort_values("Lift", ascending=False).round(4))
        st.caption("Gunakan sebagai dasar rekomendasi produk pelengkap (cross-selling) ketika pelanggan membeli produk terpilih.")

    with tabs[3]:
        from collections import Counter
        freq = Counter()
        for a, b in zip(uniq["Antecedent"], uniq["Consequent"]):
            freq[a] += 1
            freq[b] += 1
        tp = pd.DataFrame(freq.most_common(20), columns=["Produk", "Frekuensi dalam aturan"])
        show_df(tp)
        note("Produk yang sering muncul dalam banyak aturan adalah kandidat utama strategi cross-selling, "
             "tetapi tetap perlu dinilai bersama confidence dan lift.")


def page_data(data, mask):
    st.title("🗂️ Data Hasil Preprocessing")
    st.caption("Pratinjau data yang sudah dibersihkan beserta kolom turunan.")
    flt = data.loc[mask]
    c = st.columns(3)
    c[0].metric("Baris (sesuai filter)", num(len(flt)))
    c[1].metric("Jumlah kolom", num(flt.shape[1]))
    c[2].metric("Ukuran memori", f"{flt.memory_usage(deep=True).sum() / 1e6:,.0f} MB")
    cats = ["Semua"] + list(flt["Transaction_Category"].cat.categories)
    pick = st.selectbox("Kategori transaksi", cats)
    view = flt if pick == "Semua" else flt[flt["Transaction_Category"] == pick]
    show_df(view.head(500), height=460)
    st.caption("Menampilkan maksimal 500 baris pertama.")
    st.markdown("**Ekspor**")
    if st.button("Siapkan berkas CSV (sesuai filter)"):
        with st.spinner("Menyiapkan berkas…"):
            st.session_state["csv_blob"] = view.to_csv(index=False).encode("utf-8")
    if "csv_blob" in st.session_state:
        st.download_button("⬇️ Unduh Online_Retail_Preprocessed.csv", st.session_state["csv_blob"],
                           file_name="Online_Retail_Preprocessed.csv", mime="text/csv")


def landing():
    st.title("🛒 Dashboard Analitik Online Retail II")
    st.markdown(
        """
        Aplikasi ini mengubah notebook **FP_of_DMV** menjadi dashboard interaktif.

        **Untuk memulai**, unggah dataset `online_retail_II.xlsx` (atau CSV dengan kolom yang sama) melalui
        sidebar, atau letakkan berkas tersebut pada folder yang sama dengan aplikasi.

        Kolom yang dibutuhkan: `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`,
        `Price`, `Customer ID`, `Country`.
        """
    )
    note("Dataset penuh berisi ratusan ribu baris. Pembacaan Excel dan preprocessing pertama dapat memakan "
         "waktu beberapa menit; setelah itu hasil disimpan dalam cache sehingga navigasi berjalan cepat. "
         "Untuk deployment dengan memori terbatas, gunakan CSV yang sudah dipangkas.", kind="warn")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    with st.sidebar:
        st.markdown("## 🛒 Online Retail II")
        st.caption("Final Project · Data Mining & Visualization")
        up = st.file_uploader("Unggah dataset", type=["xlsx", "xls", "csv"])
        sheet_label = st.radio("Sheet Excel", ["Sheet pertama (sesuai notebook)", "Gabungkan semua sheet"],
                               help="Dataset UCI memiliki dua sheet (2009–2010 dan 2010–2011). "
                                    "Notebook memakai sheet pertama.")
        sheet_mode = "all" if sheet_label.startswith("Gabungkan") else "first"

    src, name, size = None, None, 0
    if up is not None:
        src, name, size = up, up.name, up.size
    else:
        for p in LOCAL_CANDIDATES:
            if os.path.exists(p):
                src, name, size = p, os.path.basename(p), os.path.getsize(p)
                break
    if src is None:
        landing()
        return

    try:
        data, stats = load_clean(src, name, size, sheet_mode)
    except Exception as e:  # noqa: BLE001
        st.error(f"Gagal memuat dataset: {e}")
        return

    with st.sidebar:
        st.success(f"Dataset aktif: {name}")
        st.divider()
        page = st.radio("Navigasi", [
            "Ringkasan", "Kualitas & Cleaning Data", "Pola Waktu", "Revenue",
            "Produk", "Segmentasi RFM", "Market Basket", "Data Preprocessing"])
        st.divider()
        st.markdown("**Filter analisis**")
        dmin, dmax = data["InvoiceDate"].min().date(), data["InvoiceDate"].max().date()
        rng = st.date_input("Rentang tanggal", value=(dmin, dmax), min_value=dmin, max_value=dmax)
        d0, d1 = (rng[0], rng[1]) if isinstance(rng, (tuple, list)) and len(rng) == 2 else (dmin, dmax)
        all_countries = sorted(data["Country"].astype(str).unique())
        countries = st.multiselect("Negara", all_countries, placeholder="Semua negara")
        st.caption("Filter berlaku untuk halaman analisis. Halaman kualitas data selalu memakai seluruh data.")

    mask = ((data["InvoiceDate"] >= pd.Timestamp(d0))
            & (data["InvoiceDate"] < pd.Timestamp(d1) + pd.Timedelta(days=1)))
    if countries:
        mask &= data["Country"].isin(countries)

    needs_sales = page in {"Ringkasan", "Pola Waktu", "Revenue", "Produk", "Segmentasi RFM", "Market Basket"}
    sales = None
    if needs_sales:
        sales = data.loc[mask & (data["Transaction_Category"] == "Normal Transaction"), SALES_COLS]

    if page == "Ringkasan":
        page_ringkasan(data.loc[mask], stats, sales)
    elif page == "Kualitas & Cleaning Data":
        page_kualitas(data, stats)
    elif page == "Pola Waktu":
        page_waktu(data, mask, sales)
    elif page == "Revenue":
        page_revenue(sales)
    elif page == "Produk":
        page_produk(sales)
    elif page == "Segmentasi RFM":
        page_rfm(sales)
    elif page == "Market Basket":
        page_basket(sales)
    else:
        page_data(data, mask)


main()
