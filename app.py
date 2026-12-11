"""
Dashboard Segmentasi Pelanggan Mall
Final Project Data Mining dan Visualisasi - Departemen Statistika ITS (Kelompok 21)
Dataset: Mall Customer Segmentation Data (Kaggle)

Model utama: K-Means (k = 5) pada Pendapatan Tahunan dan Spending Score (distandardisasi).
Langkah pengolahan data dijelaskan di presentasi; dashboard ini fokus pada hasil.

Jalankan lokal:  streamlit run app.py
"""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Dashboard Segmentasi Pelanggan Mall",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Tema
# ---------------------------------------------------------------------------
NAVY = "#F3EFFB"
BLUE = "#8B78E0"
DEEP = {"lav": "#5B4BB8", "pink": "#C2407A", "mint": "#13805F", "butter": "#9A7400", "peach": "#C2571C"}
INK = "#2B3350"
MUTED = "#6B7090"
LINE = "#ECE7F7"
BG = "#FBFAFE"

SEG_ORDER = [
    "Premium (Target Utama)",
    "Hemat Berpenghasilan Tinggi",
    "Pelanggan Standar",
    "Impulsif / Konsumtif",
    "Hemat Berpenghasilan Rendah",
]
SEG_SHORT = {
    "Premium (Target Utama)": "Premium",
    "Hemat Berpenghasilan Tinggi": "Hemat Tinggi",
    "Pelanggan Standar": "Standar",
    "Impulsif / Konsumtif": "Impulsif",
    "Hemat Berpenghasilan Rendah": "Hemat Rendah",
}
SEG_COLOR = {
    "Premium (Target Utama)": "#A99BEF",
    "Hemat Berpenghasilan Tinggi": "#F6D57A",
    "Pelanggan Standar": "#7ED3B8",
    "Impulsif / Konsumtif": "#F49AC1",
    "Hemat Berpenghasilan Rendah": "#FFB38A",
}
SEG_SYMBOL = {
    "Premium (Target Utama)": "circle",
    "Hemat Berpenghasilan Tinggi": "diamond",
    "Pelanggan Standar": "square",
    "Impulsif / Konsumtif": "triangle-up",
    "Hemat Berpenghasilan Rendah": "cross",
}
SEG_ICON = {
    "Premium (Target Utama)": "workspace_premium",
    "Hemat Berpenghasilan Tinggi": "savings",
    "Pelanggan Standar": "groups",
    "Impulsif / Konsumtif": "local_mall",
    "Hemat Berpenghasilan Rendah": "price_check",
}
PRIORITY = {
    "Premium (Target Utama)": (1, "Pertahankan", "Nilai tertinggi saat ini; jaga loyalitasnya."),
    "Hemat Berpenghasilan Tinggi": (2, "Aktifkan", "Daya beli tinggi tetapi belanjanya masih rendah."),
    "Pelanggan Standar": (3, "Kembangkan", "Segmen terbesar; dorong naik ke segmen bernilai lebih tinggi."),
    "Impulsif / Konsumtif": (4, "Jaga", "Sudah aktif berbelanja; cukup promo berbiaya rendah."),
    "Hemat Berpenghasilan Rendah": (5, "Efisienkan", "Daya beli dan minat rendah; promo massal hemat biaya."),
}
STRATEGY = {
    "Premium (Target Utama)": [
        "Program loyalitas bertingkat (VIP) dan layanan personal",
        "Akses awal produk baru dan kolaborasi brand premium",
        "Pantau agar tidak berpindah ke mall pesaing",
    ],
    "Hemat Berpenghasilan Tinggi": [
        "Komunikasi berbasis kualitas dan nilai, bukan diskon murah",
        "Undangan event eksklusif untuk memancing kunjungan",
        "Uji coba promo kecil dulu untuk mengukur responsnya",
    ],
    "Pelanggan Standar": [
        "Program poin member dan bundling produk",
        "Event keluarga akhir pekan untuk menambah kunjungan",
        "Dorong naik kelas lewat penawaran bertahap",
    ],
    "Impulsif / Konsumtif": [
        "Flash sale, promo media sosial, dan produk yang sedang tren",
        "Poin reward untuk menjaga frekuensi belanja",
        "Hindari mendorong belanja berbasis kredit",
    ],
    "Hemat Berpenghasilan Rendah": [
        "Voucher dan diskon kebutuhan pokok",
        "Promo massal berbiaya rendah",
        "Bukan prioritas anggaran promosi besar",
    ],
}
GENDER_ID = {"Female": "Perempuan", "Male": "Laki-laki"}

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,0,0');

html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], button, input, label, textarea {{
    font-family: 'Inter', 'Segoe UI', sans-serif;
}}
.material-symbols-rounded {{ font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal;
    font-size: 22px; line-height: 1; display: inline-block; -webkit-font-smoothing: antialiased; }}
[data-testid="stAppViewContainer"] {{ background: {BG}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"] {{ right: 1rem; }}
.block-container {{ padding: 1.6rem 2.2rem 2rem 2.2rem; max-width: 1500px; }}
h1, h2, h3 {{ color: {INK}; }}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {{ background: {NAVY}; }}
[data-testid="stSidebar"] > div:first-child {{ padding-top: 0.6rem; }}
[data-testid="stSidebar"] {{ border-right: 1px solid #E4DDF5; }}
[data-testid="stSidebar"] * {{ color: {INK}; }}
.brand {{ display: flex; align-items: center; gap: 12px; padding: 6px 4px 12px 4px; }}
.brand-strip {{ height: 6px; border-radius: 3px; margin: 0 4px 20px 4px;
    background: linear-gradient(90deg, #A99BEF 0 20%, #F6D57A 20% 40%, #7ED3B8 40% 60%, #F49AC1 60% 80%, #FFB38A 80% 100%); }}
.brand .logo {{ width: 40px; height: 40px; border-radius: 12px; background: {BLUE};
    display: flex; align-items: center; justify-content: center; }}
.brand .logo span {{ color: {INK} !important; font-size: 24px; }}
.brand .n {{ color: {INK} !important; font-weight: 800; font-size: 1.02rem; line-height: 1.15; }}
.brand .s {{ color: {MUTED} !important; font-size: .78rem; }}
.side-h {{ color: #8A86A8 !important; font-size: .72rem; font-weight: 700; letter-spacing: .06em;
    margin: 18px 4px 8px 4px; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 4px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
    width: 100%; padding: 10px 12px; border-radius: 10px; margin: 0; transition: background .15s; }}
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stRadioGroup"],
[data-testid="stSidebar"] [role="radiogroup"] {{ width: 100%; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ align-items: stretch; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {{ box-sizing: border-box; width: 100% !important; max-width: 100%; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {{ display: none; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{ background: #F6D57A; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] span {{ color: {INK} !important; font-weight: 700; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(169,155,239,.18); }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: #F6D57A; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) span {{ color: {INK} !important; }}
[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: .93rem; font-weight: 500; }}
[data-testid="stSidebar"] .stDownloadButton, [data-testid="stSidebar"] .stDownloadButton button {{ width: 100%; }}
[data-testid="stSidebar"] .stDownloadButton button {{ background: #FFFEFD; border: 1px solid #E4DDF5;
    border-radius: 12px; justify-content: flex-start; padding: 12px 14px; }}
[data-testid="stSidebar"] .stDownloadButton button:hover {{ background: #fff; border-color: #A99BEF; }}
[data-testid="stSidebar"] .stDownloadButton button p {{ color: {INK} !important; font-weight: 600; }}
.side-foot {{ color: #8A86A8 !important; font-size: .74rem; margin-top: 26px; line-height: 1.5; }}

/* ---------- Header ---------- */
.ph-t {{ font-size: 1.7rem; font-weight: 800; color: {INK}; margin: 0; line-height: 1.2; }}
.ph-s {{ color: {MUTED}; font-size: .92rem; margin-top: 4px; }}
.chip {{ display: flex; align-items: center; gap: 10px; background: #fff; border: 1px solid {LINE};
    border-radius: 12px; padding: 8px 14px; }}
.chip .av {{ width: 34px; height: 34px; border-radius: 50%; background: #A99BEF; color: {INK};
    display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: .85rem; }}
.chip .a {{ font-weight: 700; font-size: .86rem; color: {INK}; line-height: 1.2; }}
.chip .b {{ font-size: .75rem; color: {MUTED}; }}
[data-testid="stSelectbox"] label p {{ font-size: .75rem; color: {MUTED}; font-weight: 600; }}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {{ background: #fff; border-color: {LINE}; border-radius: 10px; }}

/* ---------- Kartu ---------- */
[class*="st-key-card"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 16px;
    padding: 18px 20px 14px 20px; box-shadow: 0 1px 2px rgba(15,23,42,.04); }}
.ch {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 2px; }}
.ch .t {{ font-weight: 700; font-size: 1rem; color: {INK}; }}
.ch .s {{ font-size: .8rem; color: {MUTED}; }}
.kpi {{ background: #fff; border: 1px solid {LINE}; border-radius: 16px; padding: 18px 20px; min-height: 186px; box-sizing: border-box;
    box-shadow: 0 1px 2px rgba(15,23,42,.04); height: 100%; }}
.kpi .ic {{ width: 42px; height: 42px; border-radius: 50%; display: flex; align-items: center;
    justify-content: center; margin-bottom: 14px; }}
.kpi .l {{ font-size: .84rem; color: {MUTED}; font-weight: 500; }}
.kpi .v {{ font-size: 1.7rem; font-weight: 800; color: {INK}; margin: 2px 0 6px 0; letter-spacing: -.01em; }}
.kpi .v small {{ font-size: .95rem; font-weight: 600; color: {MUTED}; }}
.kpi .d {{ font-size: .78rem; color: {MUTED}; }}
.kpi .d b {{ font-weight: 700; }}
.up {{ color: #059669; }} .down {{ color: #DC2626; }} .warn {{ color: #D97706; }}

/* tabel profil */
.pt {{ width: 100%; border-collapse: collapse; font-size: .86rem; border: none !important; }}
.pt tr, .pt th, .pt td {{ border-left: none !important; border-right: none !important; border-top: none !important; background: transparent !important; }}
.pt th {{ text-align: right; color: {MUTED}; font-weight: 600; font-size: .76rem; padding: 8px 6px;
    border-bottom: 1px solid {LINE}; }}
.pt th:first-child, .pt td:first-child {{ text-align: left; }}
.pt td {{ padding: 10px 6px; border-bottom: 1px solid #F1F4F9; text-align: right; color: {INK}; }}
.pt tr:last-child td {{ border-bottom: none; }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }}

/* daftar aksi */
.act {{ display: flex; align-items: center; gap: 12px; padding: 10px 0; border-bottom: 1px solid #F1F4F9; }}
.act:last-child {{ border-bottom: none; }}
.act .ti {{ width: 38px; height: 38px; border-radius: 10px; display: flex; align-items: center;
    justify-content: center; flex: none; }}
.act .ti span {{ color: {INK} !important; font-size: 20px; }}
.act .m {{ flex: 1; min-width: 0; }}
.act .m .a {{ font-weight: 700; font-size: .88rem; color: {INK}; }}
.act .m .b {{ font-size: .76rem; color: {MUTED}; }}
.act .r {{ font-weight: 700; font-size: .9rem; color: {INK}; text-align: right; }}
.act .r small {{ display: block; font-weight: 500; font-size: .72rem; color: {MUTED}; }}

.legend-row {{ display: flex; justify-content: space-between; align-items: center; padding: 6px 0; font-size: .85rem; }}
.legend-row .n {{ color: {INK}; font-weight: 600; }}
.legend-row .p {{ color: {MUTED}; font-size: .78rem; }}

.badge {{ display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: .78rem; font-weight: 700; }}
.seg-head {{ display: flex; align-items: center; gap: 14px; }}
.seg-head .ti {{ width: 52px; height: 52px; border-radius: 14px; display: flex; align-items: center; justify-content: center; }}
.seg-head .ti span {{ color: {INK} !important; font-size: 28px; }}
.seg-head .n {{ font-size: 1.25rem; font-weight: 800; color: {INK}; }}
.strat li {{ margin-bottom: 6px; color: {INK}; font-size: .9rem; }}
.rule {{ background: #FFF8E6; border: 1px dashed #F6D57A; border-radius: 12px; padding: 12px 14px;
    font-size: .88rem; color: {INK}; }}
.result {{ border-radius: 16px; padding: 20px 22px; color: {INK}; }}
.result .k {{ font-size: .8rem; opacity: .85; }}
.result .n {{ font-size: 1.5rem; font-weight: 800; margin: 2px 0 8px 0; }}
[data-testid="stSegmentedControl"] button {{ border-radius: 10px; }}
div[data-testid="stDataFrame"] {{ border-radius: 12px; }}
</style>
""",
    unsafe_allow_html=True,
)

PLOT = dict(
    template="plotly_white",
    font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#334155"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=8, r=8, t=8, b=8),
    hoverlabel=dict(bgcolor="white", font_size=12, font_family="Inter, sans-serif", bordercolor=LINE),
)


def style(fig, height=340, **kw):
    fig.update_layout(**{**PLOT, **kw}, height=height)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, ticks="", title_font=dict(size=12, color=MUTED))
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False, showline=False, title_font=dict(size=12, color=MUTED))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "displayModeBar": False})


def icon(name, color=INK):
    return f'<span class="material-symbols-rounded" style="color:{color}">{name}</span>'


def tint(hex_color, alpha="1F"):
    return f"{hex_color}{alpha}"


def card_header(title, sub=""):
    st.markdown(f'<div class="ch"><span class="t">{title}</span><span class="s">{sub}</span></div>',
                unsafe_allow_html=True)


def kpi(col, ic, color, label, value, detail, bg=None):
    col.markdown(
        f'<div class="kpi"><div class="ic" style="background:{bg or tint(color)}">{icon(ic, color)}</div>'
        f'<div class="l">{label}</div><div class="v">{value}</div><div class="d">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def fmt(x, d=1):
    return f"{x:,.{d}f}"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
APP_DIR = Path(__file__).parent
FEATURES = ["Annual_Income", "Spending_Score"]
DT_FEATURES = ["Age", "Annual_Income", "Spending_Score", "Gender_Male"]
DT_LABELS = {"Age": "Usia", "Annual_Income": "Pendapatan", "Spending_Score": "Spending", "Gender_Male": "Laki-laki"}


def find_data_file():
    for p in (APP_DIR / "data" / "Mall_Customers.csv", APP_DIR / "Mall_Customers.csv"):
        if p.exists():
            return p
    for p in sorted(APP_DIR.rglob("*.csv")):
        if "mall" in p.name.lower():
            return p
    return None


DATA_PATH = find_data_file()
if DATA_PATH is None:
    st.error("File **Mall_Customers.csv** tidak ditemukan. Upload file itu ke GitHub "
             "(di folder `data/` atau sejajar dengan `app.py`), lalu muat ulang aplikasi.")
    st.stop()


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns={
        "Genre": "Gender",
        "Annual Income (k$)": "Annual_Income",
        "Spending Score (1-100)": "Spending_Score",
    })
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Gender"] = df["Gender"].astype(str).str.strip().str.title()
    df["Gender_Male"] = (df["Gender"] == "Male").astype(int)
    df["Kelompok_Usia"] = pd.cut(df["Age"], bins=[17, 25, 35, 45, 55, 70],
                                 labels=["18-25", "26-35", "36-45", "46-55", "56-70"]).astype(str)
    return df


def segment_name(income, spend):
    inc = "Rendah" if income < 40 else ("Tinggi" if income > 70 else "Menengah")
    sp = "Rendah" if spend < 40 else ("Tinggi" if spend > 60 else "Menengah")
    return {
        ("Tinggi", "Tinggi"): "Premium (Target Utama)",
        ("Tinggi", "Rendah"): "Hemat Berpenghasilan Tinggi",
        ("Rendah", "Tinggi"): "Impulsif / Konsumtif",
        ("Rendah", "Rendah"): "Hemat Berpenghasilan Rendah",
        ("Menengah", "Menengah"): "Pelanggan Standar",
    }.get((inc, sp), "Pelanggan Standar")


def relabel(labels, feat):
    tmp = feat.copy()
    tmp["_l"] = labels
    order = tmp.groupby("_l")[FEATURES].mean().sort_values(FEATURES).index.tolist()
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[l] for l in labels]), mapping


@st.cache_resource
def fit_models(path: str):
    df = load_data(path)
    scaler = StandardScaler().fit(df[FEATURES])
    X = scaler.transform(df[FEATURES])
    km = KMeans(n_clusters=5, n_init=20, random_state=RANDOM_STATE).fit(X)
    labels, km_map = relabel(km.labels_, df[FEATURES])
    prof = df.assign(c=labels).groupby("c")[FEATURES].mean()
    seg_of = {c: segment_name(r.Annual_Income, r.Spending_Score) for c, r in prof.iterrows()}

    # metode pembanding
    hc, _ = relabel(AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(X), df[FEATURES])
    gm = GaussianMixture(5, covariance_type="full", n_init=10, random_state=RANDOM_STATE).fit(X)
    gl_raw = gm.predict(X)
    gl, _ = relabel(gl_raw, df[FEATURES])
    gmm_map = pd.crosstab(gl_raw, labels).idxmax(axis=1).to_dict()

    metrics = {}
    for name, lab in (("K-Means", labels), ("Hierarchical (Ward)", hc), ("GMM", gl)):
        metrics[name] = dict(Silhouette=silhouette_score(X, lab), DBI=davies_bouldin_score(X, lab),
                             CH=calinski_harabasz_score(X, lab))
    ari = {
        "K-Means vs Ward": adjusted_rand_score(labels, hc),
        "K-Means vs GMM": adjusted_rand_score(labels, gl),
        "Ward vs GMM": adjusted_rand_score(hc, gl),
    }
    agree = float(((labels == hc) & (labels == gl)).mean())

    # Decision Tree
    Xd = df[DT_FEATURES]
    Xtr, Xte, ytr, yte = train_test_split(Xd, labels, test_size=0.3, stratify=labels, random_state=RANDOM_STATE)
    tree_eval = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE).fit(Xtr, ytr)
    cv = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE), Xd, labels,
                         cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE))
    tree = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE).fit(Xd, labels)
    return dict(scaler=scaler, km=km, km_map=km_map, labels=labels, seg_of=seg_of, gm=gm, gmm_map=gmm_map,
                metrics=metrics, ari=ari, agree=agree, tree=tree, acc=tree_eval.score(Xte, yte),
                cv=(cv.mean(), cv.std()), importance=dict(zip(DT_FEATURES, tree.feature_importances_)))


def gmm_proba(M, Xs):
    pr = M["gm"].predict_proba(Xs)
    P = np.zeros((len(Xs), 5))
    for r in range(5):
        P[:, M["gmm_map"].get(r, r)] += pr[:, r]
    return P


def predict_segment(M, age, gender, income, spend):
    Xs = M["scaler"].transform(pd.DataFrame([[income, spend]], columns=FEATURES))
    c = M["km_map"][int(M["km"].predict(Xs)[0])]
    P = gmm_proba(M, Xs)[0]
    return c, P


def tree_path(M, age, gender, income, spend):
    t = M["tree"]
    x = pd.DataFrame([[age, 1 if gender == "Laki-laki" else 0, income, spend]],
                     columns=["Age", "Gender_Male", "Annual_Income", "Spending_Score"])[DT_FEATURES]
    node_ids = t.decision_path(x).indices
    tt = t.tree_
    parts = []
    for n in node_ids:
        if tt.children_left[n] == -1:
            continue
        f = DT_FEATURES[tt.feature[n]]
        thr = tt.threshold[n]
        op = "≤" if x.iloc[0][f] <= thr else ">"
        parts.append(f"{DT_LABELS[f]} {op} {thr:.1f}")
    return " DAN ".join(parts)


def tree_rules(M):
    t = M["tree"]
    tt = t.tree_
    rows = []

    def walk(node, conds):
        if tt.children_left[node] == -1:
            c = int(t.classes_[np.argmax(tt.value[node][0])])
            b = {}
            for f, op, thr in conds:
                lo, hi = b.get(f, (-np.inf, np.inf))
                b[f] = (lo, min(hi, thr)) if op == "<=" else (max(lo, thr), hi)
            txt = []
            for f, (lo, hi) in b.items():
                if lo > -np.inf and hi < np.inf:
                    txt.append(f"{lo:g} < {f} ≤ {hi:g}")
                elif hi < np.inf:
                    txt.append(f"{f} ≤ {hi:g}")
                else:
                    txt.append(f"{f} > {lo:g}")
            rows.append({"Aturan": " DAN ".join(txt), "Segmen": SEG_SHORT[M["seg_of"][c]],
                         "Pelanggan": int(tt.n_node_samples[node])})
            return
        f = DT_LABELS[DT_FEATURES[tt.feature[node]]]
        thr = round(float(tt.threshold[node]), 1)
        walk(tt.children_left[node], conds + [(f, "<=", thr)])
        walk(tt.children_right[node], conds + [(f, ">", thr)])

    walk(0, [])
    return pd.DataFrame(rows)


def to_excel(sheets: dict) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()


df = load_data(str(DATA_PATH))
M = fit_models(str(DATA_PATH))
df["Cluster"] = M["labels"]
df["Segmen"] = df["Cluster"].map(M["seg_of"])
df["Gender_ID"] = df["Gender"].map(GENDER_ID)
P_all = gmm_proba(M, M["scaler"].transform(df[FEATURES]))
SEG_STATS = df.groupby("Segmen").agg(n=("CustomerID", "count"), usia=("Age", "mean"),
                                     inc=("Annual_Income", "mean"), sp=("Spending_Score", "mean"),
                                     male=("Gender_Male", "mean")).reindex(SEG_ORDER)


def export_table(d):
    out = d[["CustomerID", "Gender_ID", "Age", "Annual_Income", "Spending_Score", "Segmen"]].copy()
    out.columns = ["CustomerID", "Gender", "Usia", "Pendapatan (k$)", "Spending Score", "Segmen"]
    out["Prioritas"] = out["Segmen"].map(lambda s: PRIORITY[s][0])
    out["Aksi"] = out["Segmen"].map(lambda s: PRIORITY[s][1])
    return out


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
PAGES = {
    ":material/dashboard: Ringkasan": "ringkasan",
    ":material/groups: Profil Segmen": "segmen",
    ":material/campaign: Target Promosi": "target",
    ":material/person_search: Prediksi Segmen": "prediksi",
    ":material/insights: Kualitas Model": "model",
}
with st.sidebar:
    st.markdown(
        f'<div class="brand"><div class="logo" style="background:#A99BEF">{icon("storefront", INK)}</div>'
        '<div><div class="n">MALL INSIGHT</div><div class="s">Segmentasi Pelanggan</div></div></div>'
        '<div class="brand-strip"></div>',
        unsafe_allow_html=True,
    )
    page = PAGES[st.radio("Menu", list(PAGES), label_visibility="collapsed", key="menu")]
    st.markdown('<div class="side-h">AKSI CEPAT</div>', unsafe_allow_html=True)
    st.download_button(
        ":material/download: Unduh data segmen",
        data=to_excel({"Segmen Pelanggan": export_table(df)}),
        file_name="segmen_pelanggan_mall.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="dl_all", width="stretch",
    )
    hid = df[df["Segmen"] == "Hemat Berpenghasilan Tinggi"]
    st.download_button(
        ":material/target: Unduh target aktivasi",
        data=export_table(hid).to_csv(index=False).encode("utf-8"),
        file_name="target_aktivasi_hemat_tinggi.csv",
        mime="text/csv",
        key="dl_target_side", width="stretch",
    )
    st.markdown(
        '<div class="side-foot">Model: K-Means, k = 5<br>Fitur: pendapatan & spending score<br><br>'
        '© 2026 Kelompok 21 · FP Data Mining & Visualisasi · Statistika ITS</div>',
        unsafe_allow_html=True,
    )


def page_header(title, subtitle, filters=False):
    if filters:
        c1, c2, c3, c4 = st.columns([3.2, 1.1, 1.1, 1.5], vertical_alignment="bottom")
    else:
        c1, c4 = st.columns([5.4, 1.5], vertical_alignment="bottom")
    c1.markdown(f'<div class="ph-t">{title}</div><div class="ph-s">{subtitle}</div>', unsafe_allow_html=True)
    g = a = None
    if filters:
        g = c2.selectbox("Gender", ["Semua", "Perempuan", "Laki-laki"], key="f_gender")
        a = c3.selectbox("Kelompok usia", ["Semua", "18-25", "26-35", "36-45", "46-55", "56-70"], key="f_age")
    c4.markdown(
        '<div class="chip"><div class="av">K21</div><div><div class="a">Kelompok 21</div>'
        '<div class="b">Data: Kaggle · 200 pelanggan</div></div></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    return g, a


def apply_filters(d, g, a):
    if g and g != "Semua":
        d = d[d["Gender_ID"] == g]
    if a and a != "Semua":
        d = d[d["Kelompok_Usia"] == a]
    return d


def filter_note(g, a):
    parts = [p for p in (g, a) if p and p != "Semua"]
    return "Filter: " + ", ".join(parts) if parts else "Semua pelanggan"


# ---------------------------------------------------------------------------
# Halaman: Ringkasan
# ---------------------------------------------------------------------------
if page == "ringkasan":
    g, a = page_header("Dashboard Segmentasi Pelanggan",
                       "Ringkasan lima segmen pelanggan mall dan prioritas promosinya", filters=True)
    d = apply_filters(df, g, a)
    if d.empty:
        st.info("Tidak ada pelanggan untuk kombinasi filter ini. Ubah filter Gender atau Kelompok usia.")
        st.stop()
    n = len(d)
    n_hid = int((d["Segmen"] == "Hemat Berpenghasilan Tinggi").sum())
    n_prem = int((d["Segmen"] == "Premium (Target Utama)").sum())
    inc_all, sp_all = df["Annual_Income"].mean(), df["Spending_Score"].mean()

    def vs(val, ref):
        diff = val - ref
        cls = "up" if diff >= 0 else "down"
        arrow = "▲" if diff >= 0 else "▼"
        return f'<b class="{cls}">{arrow} {abs(diff):.1f}</b> vs seluruh pelanggan'

    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "group", DEEP["lav"], "Total Pelanggan", f"{n}",
        f'<b>{(d["Gender"] == "Female").mean() * 100:.0f}%</b> perempuan · {filter_note(g, a).lower()}')
    kpi(k2, "payments", DEEP["mint"], "Rata-rata Pendapatan", f'{d["Annual_Income"].mean():.1f} <small>k$</small>',
        vs(d["Annual_Income"].mean(), inc_all) if n < len(df) else f'Median {d["Annual_Income"].median():.1f} k$')
    kpi(k3, "shopping_bag", DEEP["pink"], "Rata-rata Spending Score", f'{d["Spending_Score"].mean():.1f} <small>/ 100</small>',
        vs(d["Spending_Score"].mean(), sp_all) if n < len(df) else f'Median {d["Spending_Score"].median():.0f}')
    kpi(k4, "savings", DEEP["butter"], "Potensi Tersembunyi", f"{n_hid} <small>pelanggan</small>",
        f'<b class="warn">{n_hid / n * 100:.1f}%</b> dari pelanggan terpilih')
    st.write("")

    left, right = st.columns([2.15, 1])
    with left:
        with st.container(key="card_map"):
            card_header("Peta Segmen Pelanggan", "Pendapatan tahunan vs spending score")
            focus = st.segmented_control(
                "Sorot", ["Semua"] + [SEG_SHORT[s] for s in SEG_ORDER], default="Semua",
                key="focus", label_visibility="collapsed")
            focus = focus or "Semua"
            fig = go.Figure()
            for s in SEG_ORDER:
                sub = d[d["Segmen"] == s]
                if sub.empty:
                    continue
                on = focus in ("Semua", SEG_SHORT[s])
                fig.add_trace(go.Scatter(
                    x=sub["Annual_Income"], y=sub["Spending_Score"], mode="markers", name=SEG_SHORT[s],
                    marker=dict(size=10 if on else 8, color=SEG_COLOR[s] if on else "#E2DEEE",
                                symbol=SEG_SYMBOL[s], line=dict(width=1, color="#8A86A8" if on else "white"), opacity=1 if on else 0.6),
                    customdata=np.stack([sub["CustomerID"], sub["Gender_ID"], sub["Age"]], axis=-1),
                    hovertemplate=(f"<b>{SEG_SHORT[s]}</b><br>ID %{{customdata[0]}} · %{{customdata[1]}}, "
                                   "%{customdata[2]} th<br>Pendapatan %{x} k$<br>Spending %{y}<extra></extra>"),
                ))
            fig.update_xaxes(title="Pendapatan tahunan (k$)", showgrid=True, gridcolor="#EEF2F7")
            fig.update_yaxes(title="Spending score")
            show(style(fig, height=380, legend=dict(orientation="h", y=1.08, x=0, font=dict(size=12)),
                       margin=dict(l=8, r=8, t=30, b=8)))
    with right:
        with st.container(key="card_donut"):
            card_header("Distribusi Segmen", filter_note(g, a))
            cnt = d["Segmen"].value_counts().reindex(SEG_ORDER).fillna(0).astype(int)
            fig = go.Figure(go.Pie(
                labels=[SEG_SHORT[s] for s in SEG_ORDER], values=cnt.values, hole=0.7, sort=False,
                marker=dict(colors=[SEG_COLOR[s] for s in SEG_ORDER], line=dict(color="#fff", width=3)),
                textinfo="none", hovertemplate="%{label}: %{value} pelanggan (%{percent})<extra></extra>"))
            fig.add_annotation(text="Total pelanggan", showarrow=False, x=0.5, y=0.6,
                               font=dict(size=12, color=MUTED))
            fig.add_annotation(text=f"<b>{n}</b>", showarrow=False, x=0.5, y=0.42,
                               font=dict(size=26, color=INK))
            show(style(fig, height=220, showlegend=False, margin=dict(l=0, r=0, t=6, b=0)))
            rows = "".join(
                f'<div class="legend-row"><span><span class="dot" style="background:{SEG_COLOR[s]}"></span>'
                f'<span class="n">{SEG_SHORT[s]}</span></span>'
                f'<span class="p">{cnt[s]} · {cnt[s] / n * 100:.1f}%</span></div>' for s in SEG_ORDER)
            st.markdown(rows, unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        with st.container(key="card_profile"):
            card_header("Profil Rata-rata Segmen", filter_note(g, a))
            agg = d.groupby("Segmen").agg(n=("CustomerID", "count"), inc=("Annual_Income", "mean"),
                                          sp=("Spending_Score", "mean"), usia=("Age", "mean"),
                                          male=("Gender_Male", "mean")).reindex(SEG_ORDER)
            body = ""
            for s, r in agg.iterrows():
                if pd.isna(r["n"]) or r["n"] == 0:
                    continue
                body += (f'<tr><td><span class="dot" style="background:{SEG_COLOR[s]}"></span>{SEG_SHORT[s]}</td>'
                         f'<td>{int(r["n"])}</td><td>{r["inc"]:.1f}</td><td>{r["sp"]:.1f}</td>'
                         f'<td>{r["usia"]:.1f}</td><td>{r["male"] * 100:.0f}%</td></tr>')
            st.markdown('<table class="pt"><tr><th>Segmen</th><th>Pelanggan</th><th>Pendapatan (k$)</th>'
                        '<th>Spending</th><th>Usia</th><th>Laki-laki</th></tr>' + body + '</table>',
                        unsafe_allow_html=True)
    with right:
        with st.container(key="card_actions"):
            card_header("Prioritas Aksi Promosi", "urut dari prioritas tertinggi")
            items = ""
            for s in SEG_ORDER:
                rank, act, why = PRIORITY[s]
                items += (f'<div class="act"><div class="ti" style="background:{SEG_COLOR[s]}">{icon(SEG_ICON[s])}</div>'
                          f'<div class="m"><div class="a">{rank}. {act} {SEG_SHORT[s]}</div><div class="b">{why}</div></div>'
                          f'<div class="r">{int(cnt[s])}<small>pelanggan</small></div></div>')
            st.markdown(items, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Halaman: Profil Segmen
# ---------------------------------------------------------------------------
elif page == "segmen":
    page_header("Profil Segmen", "Karakteristik, perbandingan, dan strategi untuk setiap segmen")
    pick_short = st.segmented_control("Segmen", [SEG_SHORT[s] for s in SEG_ORDER], default="Hemat Tinggi",
                                      key="seg_pick", label_visibility="collapsed") or "Hemat Tinggi"
    s = next(k for k, v in SEG_SHORT.items() if v == pick_short)
    col = SEG_COLOR[s]
    sub = df[df["Segmen"] == s]
    r = SEG_STATS.loc[s]
    rank, act, why = PRIORITY[s]
    st.write("")

    def delta(v, ref, unit=""):
        diff = v - ref
        cls = "up" if diff >= 0 else "down"
        return f'<b class="{cls}">{"▲" if diff >= 0 else "▼"} {abs(diff):.1f}{unit}</b> vs rata-rata semua'

    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "group", INK, "Jumlah Pelanggan", f'{int(r["n"])}', f'<b>{r["n"] / len(df) * 100:.1f}%</b> dari total pelanggan', bg=tint(col, "66"))
    kpi(k2, "payments", INK, "Rata-rata Pendapatan", f'{r["inc"]:.1f} <small>k$</small>', delta(r["inc"], df["Annual_Income"].mean()), bg=tint(col, "66"))
    kpi(k3, "shopping_bag", INK, "Rata-rata Spending", f'{r["sp"]:.1f} <small>/ 100</small>', delta(r["sp"], df["Spending_Score"].mean()), bg=tint(col, "66"))
    kpi(k4, "cake", INK, "Rata-rata Usia", f'{r["usia"]:.1f} <small>th</small>', delta(r["usia"], df["Age"].mean(), " th"), bg=tint(col, "66"))
    st.write("")

    left, right = st.columns([1, 1.5])
    with left:
        with st.container(key="card_seginfo"):
            st.markdown(
                f'<div class="seg-head"><div class="ti" style="background:{col}">{icon(SEG_ICON[s])}</div>'
                f'<div><div class="n">{s}</div><span class="badge" style="background:{tint(col, "22")};color:{INK}">'
                f'Prioritas {rank} · {act}</span></div></div>', unsafe_allow_html=True)
            st.markdown(f'<p style="color:{MUTED};font-size:.9rem;margin:14px 0 6px 0">{why}</p>'
                        '<div class="ch"><span class="t">Strategi yang disarankan</span></div>'
                        '<ul class="strat">' + "".join(f"<li>{x}</li>" for x in STRATEGY[s]) + "</ul>",
                        unsafe_allow_html=True)
    with right:
        with st.container(key="card_compare"):
            card_header("Dibandingkan rata-rata semua pelanggan", "nilai rata-rata")
            labels = ["Pendapatan (k$)", "Spending score", "Usia (th)"]
            seg_v = [r["inc"], r["sp"], r["usia"]]
            all_v = [df["Annual_Income"].mean(), df["Spending_Score"].mean(), df["Age"].mean()]
            fig = go.Figure()
            fig.add_trace(go.Bar(y=labels, x=all_v, orientation="h", name="Semua pelanggan",
                                 marker=dict(color="#DCD8EA", cornerradius=6),
                                 text=[f"{v:.1f}" for v in all_v], textposition="outside"))
            fig.add_trace(go.Bar(y=labels, x=seg_v, orientation="h", name=SEG_SHORT[s],
                                 marker=dict(color=col, cornerradius=6),
                                 text=[f"{v:.1f}" for v in seg_v], textposition="outside"))
            fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
            fig.update_xaxes(range=[0, 110], showticklabels=False)
            show(style(fig, height=260, barmode="group", bargap=0.35, bargroupgap=0.1,
                       legend=dict(orientation="h", y=1.15, x=0), margin=dict(l=8, r=8, t=30, b=8)))

    st.write("")
    c1, c2, c3 = st.columns([1, 1.3, 1.3])
    with c1:
        with st.container(key="card_gender"):
            card_header("Komposisi Gender")
            gc = sub["Gender_ID"].value_counts().reindex(["Perempuan", "Laki-laki"]).fillna(0)
            fig = go.Figure(go.Pie(labels=gc.index, values=gc.values, hole=0.68, sort=False,
                                   marker=dict(colors=[col, "#DCD8EA"], line=dict(color="#fff", width=3)),
                                   textinfo="percent", textfont=dict(size=12), insidetextorientation="horizontal",
                                   hovertemplate="%{label}: %{value}<extra></extra>"))
            show(style(fig, height=250, legend=dict(orientation="h", y=-0.05, x=0.12), margin=dict(l=0, r=0, t=4, b=0)))
    with c2:
        with st.container(key="card_age"):
            card_header("Sebaran Usia", "jumlah pelanggan per kelompok usia")
            ac = sub["Kelompok_Usia"].value_counts().reindex(["18-25", "26-35", "36-45", "46-55", "56-70"]).fillna(0)
            fig = go.Figure(go.Bar(x=ac.index, y=ac.values, marker=dict(color=col, cornerradius=6),
                                   text=ac.values.astype(int), textposition="outside",
                                   hovertemplate="%{x} th: %{y} pelanggan<extra></extra>"))
            fig.update_yaxes(showticklabels=False, range=[0, max(ac.max() * 1.25, 1)])
            show(style(fig, height=250))
    with c3:
        with st.container(key="card_pos"):
            card_header("Posisi Segmen", "titik abu-abu = segmen lain")
            fig = go.Figure()
            o = df[df["Segmen"] != s]
            fig.add_trace(go.Scatter(x=o["Annual_Income"], y=o["Spending_Score"], mode="markers", name="Lainnya",
                                     marker=dict(size=7, color="#E2DEEE"), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=sub["Annual_Income"], y=sub["Spending_Score"], mode="markers",
                                     name=SEG_SHORT[s], marker=dict(size=9, color=col, symbol=SEG_SYMBOL[s],
                                                                    line=dict(width=1, color="white")),
                                     customdata=sub["CustomerID"],
                                     hovertemplate="ID %{customdata}<br>%{x} k$ · spending %{y}<extra></extra>"))
            fig.update_xaxes(title="Pendapatan (k$)")
            fig.update_yaxes(title="Spending")
            show(style(fig, height=250, showlegend=False))

    st.write("")
    with st.container(key="card_members"):
        card_header(f"Daftar Pelanggan · {SEG_SHORT[s]}", f"{len(sub)} pelanggan")
        tbl = export_table(sub).drop(columns=["Segmen", "Prioritas", "Aksi"])
        st.dataframe(tbl, hide_index=True, width="stretch", height=300,
                     column_config={
                         "Spending Score": st.column_config.ProgressColumn("Spending Score", min_value=0, max_value=100, format="%d"),
                         "Pendapatan (k$)": st.column_config.NumberColumn(format="%d k$"),
                     })
        st.download_button(":material/download: Unduh daftar (CSV)", tbl.to_csv(index=False).encode("utf-8"),
                           file_name=f"pelanggan_{SEG_SHORT[s].lower().replace(' ', '_')}.csv", mime="text/csv",
                           key="dl_members")

# ---------------------------------------------------------------------------
# Halaman: Target Promosi
# ---------------------------------------------------------------------------
elif page == "target":
    page_header("Target Promosi", "Pelanggan berpotensi tersembunyi dan pelanggan perbatasan antar-segmen")
    hid = df[df["Segmen"] == "Hemat Berpenghasilan Tinggi"].sort_values("Annual_Income", ascending=False)
    prem = SEG_STATS.loc["Premium (Target Utama)"]
    hs = SEG_STATS.loc["Hemat Berpenghasilan Tinggi"]
    sp_mean = SEG_STATS["sp"]
    top2 = np.argsort(-P_all, axis=1)[:, :2]
    pmax = P_all[np.arange(len(df)), top2[:, 0]]
    border = df[pmax < 0.8].copy()
    idx = border.index.to_numpy()
    border["Segmen"] = [M["seg_of"][int(c)] for c in top2[idx, 0]]
    border["P_utama"] = pmax[idx]
    border["Segmen_2"] = [M["seg_of"][int(c)] for c in top2[idx, 1]]
    border["P_2"] = P_all[idx, top2[idx, 1]]
    border["Arah"] = ["Peluang naik" if sp_mean[s2] > sp_mean[s1] else "Risiko turun"
                      for s1, s2 in zip(border["Segmen"], border["Segmen_2"])]
    n_up = int((border["Arah"] == "Peluang naik").sum())

    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "savings", DEEP["butter"], "Potensi Tersembunyi", f"{len(hid)} <small>pelanggan</small>",
        f'<b class="warn">{len(hid) / len(df) * 100:.1f}%</b> dari total pelanggan')
    kpi(k2, "trending_down", DEEP["pink"], "Selisih Spending vs Premium", f'{prem["sp"] - hs["sp"]:.1f} <small>poin</small>',
        f'Pendapatan setara: <b>{hs["inc"]:.1f}</b> vs {prem["inc"]:.1f} k$')
    kpi(k3, "swap_vert", DEEP["lav"], "Pelanggan Perbatasan", f"{len(border)} <small>pelanggan</small>",
        "Probabilitas segmen utama GMM < 0.8")
    kpi(k4, "trending_up", DEEP["mint"], "Peluang Naik Segmen", f"{n_up} <small>pelanggan</small>",
        f'<b class="down">{len(border) - n_up}</b> lainnya berisiko turun')
    st.write("")

    left, right = st.columns([1.5, 1])
    with left:
        with st.container(key="card_hidden"):
            card_header("Daftar Target Aktivasi · Hemat Tinggi", "urut dari pendapatan tertinggi")
            t = export_table(hid).drop(columns=["Segmen", "Prioritas", "Aksi"])
            st.dataframe(t, hide_index=True, width="stretch", height=360,
                         column_config={
                             "Spending Score": st.column_config.ProgressColumn("Spending Score", min_value=0, max_value=100, format="%d"),
                             "Pendapatan (k$)": st.column_config.NumberColumn(format="%d k$"),
                         })
            st.download_button(":material/download: Unduh daftar target (Excel)",
                               to_excel({"Target Aktivasi": t}), file_name="target_aktivasi.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key="dl_target")
    with right:
        with st.container(key="card_gap"):
            card_header("Hemat Tinggi vs Premium", "rata-rata segmen")
            fig = go.Figure()
            cats = ["Pendapatan (k$)", "Spending score"]
            fig.add_trace(go.Bar(x=cats, y=[prem["inc"], prem["sp"]], name="Premium",
                                 marker=dict(color=SEG_COLOR["Premium (Target Utama)"], cornerradius=6),
                                 text=[f"{prem['inc']:.1f}", f"{prem['sp']:.1f}"], textposition="outside"))
            fig.add_trace(go.Bar(x=cats, y=[hs["inc"], hs["sp"]], name="Hemat Tinggi",
                                 marker=dict(color=SEG_COLOR["Hemat Berpenghasilan Tinggi"], cornerradius=6),
                                 text=[f"{hs['inc']:.1f}", f"{hs['sp']:.1f}"], textposition="outside"))
            fig.update_yaxes(range=[0, 105], showticklabels=False)
            show(style(fig, height=300, barmode="group", bargap=0.3, legend=dict(orientation="h", y=1.12, x=0),
                       margin=dict(l=8, r=8, t=30, b=8)))
            st.markdown(f'<div class="rule">Pendapatannya hampir sama dengan Premium, tetapi spending score-nya '
                        f'<b>{prem["sp"] - hs["sp"]:.1f} poin</b> lebih rendah. Segmen ini diprioritaskan untuk '
                        'diaktifkan lewat uji coba promo.</div>', unsafe_allow_html=True)

    st.write("")
    with st.container(key="card_border"):
        card_header("Pelanggan Perbatasan", "probabilitas keanggotaan dari GMM")
        bt = pd.DataFrame({
            "CustomerID": border["CustomerID"], "Pendapatan (k$)": border["Annual_Income"],
            "Spending": border["Spending_Score"], "Segmen utama": border["Segmen"].map(SEG_SHORT),
            "P utama": border["P_utama"].round(3), "Segmen kedua": border["Segmen_2"].map(SEG_SHORT),
            "P kedua": border["P_2"].round(3), "Arah": border["Arah"],
        }).sort_values("P utama")
        st.dataframe(bt, hide_index=True, width="stretch",
                     column_config={
                         "P utama": st.column_config.ProgressColumn("P utama", min_value=0, max_value=1, format="%.3f"),
                         "P kedua": st.column_config.ProgressColumn("P kedua", min_value=0, max_value=1, format="%.3f"),
                     })
        st.caption("Peluang naik: segmen kedua belanjanya lebih tinggi. Risiko turun: sebaliknya.")

# ---------------------------------------------------------------------------
# Halaman: Prediksi Segmen
# ---------------------------------------------------------------------------
elif page == "prediksi":
    page_header("Prediksi Segmen", "Masukkan data pelanggan baru untuk mengetahui segmen dan aksi yang disarankan")
    left, right = st.columns([1, 1.6])
    with left:
        with st.container(key="card_form"):
            card_header("Data Pelanggan")
            with st.form("form_pred", border=False):
                age = st.number_input("Usia (tahun)", 18, 80, 40)
                gender = st.selectbox("Gender", ["Perempuan", "Laki-laki"])
                income = st.slider("Pendapatan tahunan (k$)", 10, 150, 85)
                spend = st.slider("Spending score (1–100)", 1, 100, 20)
                st.form_submit_button("Prediksi segmen", type="primary", width="stretch")
        with st.container(key="card_batch"):
            card_header("Prediksi banyak pelanggan", "unggah CSV")
            up = st.file_uploader("Kolom: Age, Annual_Income, Spending_Score", type="csv", key="batch",
                                  label_visibility="visible")
            if up is not None:
                try:
                    b = pd.read_csv(up).rename(columns={"Annual Income (k$)": "Annual_Income",
                                                        "Spending Score (1-100)": "Spending_Score"})
                    Xs = M["scaler"].transform(b[FEATURES])
                    cl = [M["km_map"][int(c)] for c in M["km"].predict(Xs)]
                    b["Segmen"] = [M["seg_of"][c] for c in cl]
                    b["Aksi"] = b["Segmen"].map(lambda x: PRIORITY[x][1])
                    st.dataframe(b, hide_index=True, width="stretch", height=200)
                    st.download_button(":material/download: Unduh hasil", b.to_csv(index=False).encode("utf-8"),
                                       file_name="hasil_prediksi.csv", mime="text/csv", key="dl_batch")
                except Exception as e:  # noqa: BLE001
                    st.error(f"File tidak bisa dibaca. Pastikan ada kolom Annual_Income dan Spending_Score. ({e})")

    c, P = predict_segment(M, age, gender, income, spend)
    s = M["seg_of"][c]
    col = SEG_COLOR[s]
    rank, act, why = PRIORITY[s]
    with right:
        st.markdown(
            f'<div class="result" style="background:{col}"><div class="k">Segmen hasil prediksi (K-Means)</div>'
            f'<div class="n">{s}</div><span class="badge" style="background:rgba(255,255,255,.55);color:{INK}">'
            f'Prioritas {rank} · {act}</span><p style="margin:12px 0 0 0;color:{INK};font-size:.9rem">{why}</p></div>',
            unsafe_allow_html=True)
        st.write("")
        a1, a2 = st.columns([1, 1])
        with a1:
            with st.container(key="card_prob"):
                card_header("Probabilitas Keanggotaan", "GMM")
                order = np.argsort(P)[::-1]
                fig = go.Figure(go.Bar(
                    y=[SEG_SHORT[M["seg_of"][i]] for i in order], x=P[order], orientation="h",
                    marker=dict(color=[SEG_COLOR[M["seg_of"][i]] for i in order], cornerradius=5),
                    text=[f"{p:.0%}" for p in P[order]], textposition="outside",
                    hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
                fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
                fig.update_xaxes(range=[0, 1.2], showticklabels=False)
                show(style(fig, height=230))
                if P.max() < 0.8:
                    st.caption("Pelanggan ini berada di perbatasan dua segmen (probabilitas utama < 0.8).")
        with a2:
            with st.container(key="card_where"):
                card_header("Posisi Pelanggan", "bintang = pelanggan baru")
                fig = go.Figure()
                for ss in SEG_ORDER:
                    sb = df[df["Segmen"] == ss]
                    fig.add_trace(go.Scatter(x=sb["Annual_Income"], y=sb["Spending_Score"], mode="markers",
                                             name=SEG_SHORT[ss], marker=dict(size=7, color=SEG_COLOR[ss], opacity=0.45),
                                             hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=[income], y=[spend], mode="markers", name="Baru",
                                         marker=dict(size=20, color=col, symbol="star", line=dict(width=2, color=INK)),
                                         hovertemplate="Pelanggan baru<br>%{x} k$ · spending %{y}<extra></extra>"))
                fig.update_xaxes(title="Pendapatan (k$)")
                fig.update_yaxes(title="Spending")
                show(style(fig, height=230, showlegend=False))
        with st.container(key="card_rule"):
            card_header("Alasan (aturan Decision Tree)")
            st.markdown(f'<div class="rule">JIKA {tree_path(M, age, gender, income, spend)} '
                        f'→ <b>{SEG_SHORT[M["seg_of"][int(M["tree"].predict(pd.DataFrame([[age, income, spend, 1 if gender == "Laki-laki" else 0]], columns=["Age", "Annual_Income", "Spending_Score", "Gender_Male"])[DT_FEATURES])[0])]]}</b></div>',
                        unsafe_allow_html=True)
            st.markdown('<div class="ch" style="margin-top:12px"><span class="t">Strategi yang disarankan</span></div>'
                        '<ul class="strat">' + "".join(f"<li>{x}</li>" for x in STRATEGY[s]) + "</ul>",
                        unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Halaman: Kualitas Model
# ---------------------------------------------------------------------------
elif page == "model":
    page_header("Kualitas Model", "Seberapa baik dan stabil segmentasi yang dipakai dashboard ini")
    km = M["metrics"]["K-Means"]
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "scatter_plot", DEEP["lav"], "Silhouette (K-Means)", f'{km["Silhouette"]:.3f}', "Makin mendekati 1 makin baik")
    kpi(k2, "compress", DEEP["pink"], "Davies-Bouldin Index", f'{km["DBI"]:.3f}', "Makin kecil makin baik")
    kpi(k3, "verified", DEEP["mint"], "Konsistensi 3 Metode", f'{M["agree"] * 100:.0f}%',
        f'ARI {min(M["ari"].values()):.3f}–{max(M["ari"].values()):.3f}')
    kpi(k4, "account_tree", DEEP["butter"], "Akurasi Decision Tree", f'{M["acc"]:.2f}',
        f'CV 5-fold {M["cv"][0]:.3f} ± {M["cv"][1]:.3f}')
    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        with st.container(key="card_methods"):
            card_header("Perbandingan Metode (k = 5)", "fitur: pendapatan & spending score")
            mt = pd.DataFrame(M["metrics"]).T
            fig = go.Figure(go.Bar(x=mt.index, y=mt["Silhouette"], marker=dict(color=["#A99BEF", "#F49AC1", "#7ED3B8"], cornerradius=6),
                                   text=[f"{v:.4f}" for v in mt["Silhouette"]], textposition="outside",
                                   hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
            fig.update_yaxes(range=[0, 0.7], title="Silhouette")
            show(style(fig, height=250))
            tbl = mt.reset_index().rename(columns={"index": "Metode", "DBI": "Davies-Bouldin", "CH": "Calinski-Harabasz"})
            st.dataframe(tbl, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["Silhouette", "Davies-Bouldin"]}
                         | {"Calinski-Harabasz": st.column_config.NumberColumn(format="%.2f")})
    with right:
        with st.container(key="card_imp"):
            card_header("Variabel paling menentukan", "feature importance Decision Tree")
            imp = pd.Series(M["importance"]).rename(index=DT_LABELS).sort_values()
            fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h",
                                   marker=dict(color=["#A99BEF" if v > 0 else "#DCD8EA" for v in imp.values], cornerradius=5),
                                   text=[f"{v:.3f}" for v in imp.values], textposition="outside"))
            fig.update_xaxes(range=[0, 0.75], showticklabels=False)
            fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
            show(style(fig, height=200))
        with st.container(key="card_rules"):
            card_header("Aturan Segmentasi", "Decision Tree, kedalaman 3")
            st.dataframe(tree_rules(M), hide_index=True, width="stretch",
                         column_config={"Aturan": st.column_config.TextColumn(width="large"),
                                        "Segmen": st.column_config.TextColumn(width="small"),
                                        "Pelanggan": st.column_config.NumberColumn(width="small")})
