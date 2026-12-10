"""
Dashboard Segmentasi Pelanggan Mall
Final Project Data Mining dan Visualisasi - Departemen Statistika ITS
Dataset: Mall Customer Segmentation Data (Kaggle, vjchoudhary7)

Jalankan lokal:  streamlit run app.py
"""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Segmentasi Pelanggan Mall",
    page_icon="🛍️",
    layout="wide",
)

RANDOM_STATE = 42
APP_DIR = Path(__file__).parent


def find_data_file():
    """Cari Mall_Customers.csv di folder data/ atau di folder utama repo (huruf besar/kecil bebas)."""
    for p in (APP_DIR / "data" / "Mall_Customers.csv", APP_DIR / "Mall_Customers.csv"):
        if p.exists():
            return p
    for p in sorted(APP_DIR.rglob("*.csv")):
        if "mall" in p.name.lower():
            return p
    return None


DATA_PATH = find_data_file()

# Palet kategorikal (urutan tetap, tidak di-cycle) + simbol sebagai encoding kedua
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
           "#008a17", "#6a4ce2", "#ec4647", "#5a6b7d", "#9c6b30"]
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "cross",
           "x", "star", "hexagon", "triangle-down", "pentagon"]
GENDER_COLORS = {"Female": "#ee7fac", "Male": "#257de0"}
NEUTRAL = "#5a6b7d"

FEATURE_LABELS = {
    "Age": "Usia (tahun)",
    "Annual_Income": "Pendapatan Tahunan (k$)",
    "Spending_Score": "Spending Score (1-100)",
    "Gender_Male": "Gender (1 = Male)",
}

METHOD_NAMES = {
    "kmeans": "K-Means",
    "hier": "Hierarchical (Ward)",
    "gmm": "Gaussian Mixture Model",
}

PLOT_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#191919"),
    margin=dict(l=10, r=10, t=50, b=10),
    hoverlabel=dict(bgcolor="white", font_size=12),
)


def style(fig, height=420, **kw):
    layout = {**PLOT_LAYOUT, **kw}
    fig.update_layout(**layout, height=height)
    fig.update_xaxes(showgrid=True, gridcolor="#eceff3", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#eceff3", zeroline=False)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


# ---------------------------------------------------------------------------
# Data & preprocessing
# ---------------------------------------------------------------------------
@st.cache_data
def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


if DATA_PATH is None:
    st.error(
        "File data **Mall_Customers.csv** tidak ditemukan di repository. "
        "Upload file tersebut ke GitHub (di folder `data/` atau di folder utama, sejajar dengan `app.py`), "
        "lalu muat ulang aplikasi."
    )
    st.stop()


@st.cache_data
def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df = df.rename(columns={
        "Genre": "Gender",
        "Annual Income (k$)": "Annual_Income",
        "Spending Score (1-100)": "Spending_Score",
    })
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Gender"] = df["Gender"].astype(str).str.strip().str.title()
    df["Gender_Male"] = (df["Gender"] == "Male").astype(int)
    df["Age_Group"] = pd.cut(
        df["Age"], bins=[17, 25, 35, 45, 55, 70],
        labels=["18-25", "26-35", "36-45", "46-55", "56-70"],
    ).astype(str)
    return df


def iqr_outliers(s: pd.Series):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return s[(s < lo) | (s > hi)], lo, hi


def hopkins(X: np.ndarray, frac: float = 0.1, seed: int = RANDOM_STATE, reps: int = 20) -> float:
    """Statistik Hopkins: ~0.5 = acak, mendekati 1 = ada kecenderungan cluster."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    m = max(1, int(frac * n))
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    mins, maxs = X.min(axis=0), X.max(axis=0)
    vals = []
    for _ in range(reps):
        idx = rng.choice(n, m, replace=False)
        w = nn.kneighbors(X[idx], n_neighbors=2)[0][:, 1]
        U = rng.uniform(mins, maxs, size=(m, d))
        u = nn.kneighbors(U, n_neighbors=1)[0][:, 0]
        vals.append(u.sum() / (u.sum() + w.sum()))
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------
def fit_method(method: str, X: np.ndarray, k: int):
    if method == "kmeans":
        model = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
        return model, model.labels_
    if method == "hier":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
        return model, model.labels_
    model = GaussianMixture(n_components=k, covariance_type="full",
                            n_init=10, random_state=RANDOM_STATE).fit(X)
    return model, model.predict(X)


def relabel(labels: np.ndarray, df_feat: pd.DataFrame) -> np.ndarray:
    """Urutkan label cluster berdasarkan rata-rata pendapatan lalu spending,
    supaya warna & nomor cluster konsisten antar-metode."""
    tmp = df_feat.copy()
    tmp["_l"] = labels
    sort_cols = [c for c in ["Annual_Income", "Spending_Score", "Age"] if c in tmp.columns]
    order = tmp.groupby("_l")[sort_cols].mean().sort_values(sort_cols).index.tolist()
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[l] for l in labels])


@st.cache_data
def run_clustering(df: pd.DataFrame, features: tuple, method: str, k: int):
    scaler = StandardScaler().fit(df[list(features)])
    X = scaler.transform(df[list(features)])
    model, labels = fit_method(method, X, k)
    labels = relabel(labels, df[list(features)])
    centers_scaled = np.vstack([X[labels == c].mean(axis=0) for c in range(k)])
    metrics = {
        "Silhouette": silhouette_score(X, labels),
        "Davies-Bouldin": davies_bouldin_score(X, labels),
        "Calinski-Harabasz": calinski_harabasz_score(X, labels),
    }
    return labels, centers_scaled, metrics


@st.cache_data
def k_search(df: pd.DataFrame, features: tuple, kmax: int = 10):
    X = StandardScaler().fit_transform(df[list(features)])
    rows = []
    for k in range(2, kmax + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
        hc = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        gm = GaussianMixture(n_components=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        gl = gm.predict(X)
        rows.append({
            "k": k,
            "WCSS (K-Means)": km.inertia_,
            "Silhouette K-Means": silhouette_score(X, km.labels_),
            "Silhouette Hierarchical": silhouette_score(X, hc),
            "Silhouette GMM": silhouette_score(X, gl),
            "DBI K-Means": davies_bouldin_score(X, km.labels_),
            "CH K-Means": calinski_harabasz_score(X, km.labels_),
            "BIC GMM": gm.bic(X),
            "AIC GMM": gm.aic(X),
        })
    # WCSS k=1 untuk kurva elbow
    wcss1 = float(((X - X.mean(axis=0)) ** 2).sum())
    return pd.DataFrame(rows), wcss1


def segment_name(income: float, spend: float) -> str:
    inc = "Rendah" if income < 40 else ("Tinggi" if income > 70 else "Menengah")
    sp = "Rendah" if spend < 40 else ("Tinggi" if spend > 60 else "Menengah")
    names = {
        ("Tinggi", "Tinggi"): "Premium (Target Utama)",
        ("Tinggi", "Rendah"): "Hemat Berpenghasilan Tinggi",
        ("Rendah", "Tinggi"): "Impulsif / Konsumtif",
        ("Rendah", "Rendah"): "Hemat Berpenghasilan Rendah",
        ("Menengah", "Menengah"): "Pelanggan Standar",
    }
    return names.get((inc, sp), f"Pendapatan {inc}, Belanja {sp}")


RECOMMENDATIONS = {
    "Premium (Target Utama)": (
        "Segmen paling bernilai. Prioritaskan program loyalitas eksklusif (VIP/membership tier), "
        "akses awal produk baru, layanan personal, dan kolaborasi brand premium."
    ),
    "Hemat Berpenghasilan Tinggi": (
        "Daya beli tinggi tetapi belanja rendah - potensi terbesar untuk ditingkatkan. "
        "Gunakan komunikasi berbasis kualitas & nilai (bukan diskon murah), event eksklusif, "
        "dan riset kebutuhan untuk tahu kenapa mereka belum berbelanja."
    ),
    "Impulsif / Konsumtif": (
        "Belanja tinggi meski pendapatan rendah. Tawarkan promo bundling, flash sale, poin reward, "
        "dan produk harga terjangkau yang sedang tren. Hati-hati agar tidak bergantung pada kredit."
    ),
    "Hemat Berpenghasilan Rendah": (
        "Sensitif harga. Cocok untuk promo diskon, voucher, produk kebutuhan pokok, "
        "dan program cashback. Bukan prioritas investasi marketing besar."
    ),
    "Pelanggan Standar": (
        "Segmen terbesar dan stabil. Pertahankan dengan program poin umum, newsletter promo rutin, "
        "dan event keluarga di akhir pekan untuk mendorong kunjungan."
    ),
}


def recommendation(name: str) -> str:
    return RECOMMENDATIONS.get(
        name,
        "Rancang promosi sesuai karakteristik pendapatan dan pola belanja segmen ini, "
        "lalu pantau responsnya secara berkala.",
    )


def profile_table(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    tmp = df.assign(Cluster=labels)
    prof = tmp.groupby("Cluster").agg(
        Jumlah=("CustomerID", "count"),
        Usia_Rata2=("Age", "mean"),
        Pendapatan_Rata2=("Annual_Income", "mean"),
        Spending_Rata2=("Spending_Score", "mean"),
        Persen_Male=("Gender_Male", "mean"),
    )
    prof["Persen_Male"] = prof["Persen_Male"] * 100
    prof["Proporsi (%)"] = prof["Jumlah"] / prof["Jumlah"].sum() * 100
    prof["Segmen"] = [segment_name(r.Pendapatan_Rata2, r.Spending_Rata2) for r in prof.itertuples()]
    prof = prof[["Segmen", "Jumlah", "Proporsi (%)", "Usia_Rata2", "Pendapatan_Rata2",
                 "Spending_Rata2", "Persen_Male"]]
    prof.columns = ["Segmen", "Jumlah", "Proporsi (%)", "Rata-rata Usia",
                    "Rata-rata Pendapatan (k$)", "Rata-rata Spending Score", "% Laki-laki"]
    return prof.round(2)


def cluster_scatter(df, labels, x, y, title, centers=None, new_point=None):
    k = int(labels.max()) + 1
    fig = go.Figure()
    for c in range(k):
        sub = df[labels == c]
        fig.add_trace(go.Scatter(
            x=sub[x], y=sub[y], mode="markers", name=f"Cluster {c}",
            marker=dict(size=10, color=PALETTE[c % len(PALETTE)],
                        symbol=SYMBOLS[c % len(SYMBOLS)],
                        line=dict(width=1.5, color="white"), opacity=0.9),
            customdata=np.stack([sub["CustomerID"], sub["Gender"], sub["Age"]], axis=-1),
            hovertemplate=(f"<b>Cluster {c}</b><br>ID: %{{customdata[0]}}<br>"
                           "Gender: %{customdata[1]}<br>Usia: %{customdata[2]}<br>"
                           f"{FEATURE_LABELS.get(x, x)}: %{{x}}<br>"
                           f"{FEATURE_LABELS.get(y, y)}: %{{y}}<extra></extra>"),
        ))
    if centers is not None:
        fig.add_trace(go.Scatter(
            x=centers[x], y=centers[y], mode="markers+text", name="Centroid",
            marker=dict(size=18, color="#191919", symbol="x-thin",
                        line=dict(width=3, color="#191919")),
            text=[f"C{i}" for i in centers.index], textposition="top center",
            textfont=dict(size=12, color="#191919"),
            hovertemplate="Centroid C%{text}<br>x=%{x:.1f}<br>y=%{y:.1f}<extra></extra>",
        ))
    if new_point is not None:
        fig.add_trace(go.Scatter(
            x=[new_point[x]], y=[new_point[y]], mode="markers+text", name="Pelanggan baru",
            marker=dict(size=22, color="#ec4647", symbol="star",
                        line=dict(width=2, color="#191919")),
            text=["Pelanggan baru"], textposition="bottom center",
            hovertemplate="Pelanggan baru<br>x=%{x}<br>y=%{y}<extra></extra>",
        ))
    fig.update_xaxes(title=FEATURE_LABELS.get(x, x))
    fig.update_yaxes(title=FEATURE_LABELS.get(y, y))
    return style(fig, height=520, title=title,
                 legend=dict(orientation="h", yanchor="top", y=-0.15, x=0),
                 margin=dict(l=10, r=10, t=50, b=40))


def to_excel(sheets: dict) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Prioritas segmen, GMM soft clustering, Decision Tree
# ---------------------------------------------------------------------------
PRIORITY = {
    "Premium (Target Utama)": (1, "Pertahankan", "Nilai tertinggi saat ini; jaga loyalitas agar tidak berpindah."),
    "Hemat Berpenghasilan Tinggi": (2, "Aktifkan", "Potensi tersembunyi: daya beli tinggi tetapi belum berbelanja."),
    "Pelanggan Standar": (3, "Kembangkan", "Segmen terbesar; dorong naik ke segmen yang lebih bernilai."),
    "Impulsif / Konsumtif": (4, "Jaga", "Sudah aktif berbelanja; cukup promo hemat biaya."),
    "Hemat Berpenghasilan Rendah": (5, "Efisienkan", "Daya beli dan minat rendah; promo massal berbiaya rendah."),
}


def priority_of(seg: str):
    return PRIORITY.get(seg, (99, "-", "Tentukan strategi sesuai karakteristik segmen."))


@st.cache_data
def gmm_soft(df: pd.DataFrame, features: tuple, k: int, ref_labels: np.ndarray) -> np.ndarray:
    """Probabilitas keanggotaan GMM, kolomnya disamakan dengan nomor cluster ref_labels."""
    Xs = StandardScaler().fit_transform(df[list(features)])
    g = GaussianMixture(k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    raw_lab = g.predict(Xs)
    mapping = pd.crosstab(raw_lab, ref_labels).idxmax(axis=1).to_dict()
    pr = g.predict_proba(Xs)
    P = np.zeros((len(df), k))
    for r in range(k):
        P[:, mapping.get(r, r)] += pr[:, r]
    return P


DT_FEATURES = ["Age", "Annual_Income", "Spending_Score", "Gender_Male"]


@st.cache_data
def fit_tree(df: pd.DataFrame, labels: np.ndarray, depth: int):
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.tree import DecisionTreeClassifier
    X = df[DT_FEATURES]
    Xtr, Xte, ytr, yte = train_test_split(X, labels, test_size=0.3, stratify=labels,
                                          random_state=RANDOM_STATE)
    tr = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE).fit(Xtr, ytr)
    cv = cross_val_score(DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE), X, labels,
                         cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE))
    full = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE).fit(X, labels)
    return tr, Xte, yte, cv, full


def tree_rules(tree, seg_names: dict) -> pd.DataFrame:
    """Ubah setiap daun Decision Tree menjadi aturan JIKA-MAKA."""
    t = tree.tree_
    names = [FEATURE_LABELS.get(f, f) for f in DT_FEATURES]
    rows = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            counts = t.value[node][0]
            cls = int(tree.classes_[np.argmax(counts)])
            n = int(t.n_node_samples[node])
            purity = counts.max() / counts.sum()
            # gabungkan batas per variabel agar aturan ringkas
            bounds = {}
            for f, op, thr in conds:
                lo, hi = bounds.get(f, (-np.inf, np.inf))
                bounds[f] = (lo, min(hi, thr)) if op == "<=" else (max(lo, thr), hi)
            parts = []
            for f, (lo, hi) in bounds.items():
                if lo > -np.inf and hi < np.inf:
                    parts.append(f"{lo:g} < {f} ≤ {hi:g}")
                elif hi < np.inf:
                    parts.append(f"{f} ≤ {hi:g}")
                else:
                    parts.append(f"{f} > {lo:g}")
            rows.append({"Aturan (JIKA)": " DAN ".join(parts) or "(semua)", "MAKA Cluster": cls,
                         "Segmen": seg_names.get(cls, "-"), "Jumlah pelanggan": n,
                         "Kemurnian (%)": round(purity * 100, 1)})
            return
        f = names[t.feature[node]]
        thr = round(float(t.threshold[node]), 1)
        walk(t.children_left[node], conds + [(f, "<=", thr)])
        walk(t.children_right[node], conds + [(f, ">", thr)])

    walk(0, [])
    return pd.DataFrame(rows).sort_values(["MAKA Cluster", "Jumlah pelanggan"],
                                          ascending=[True, False]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
raw = load_raw()
df = preprocess(raw)
NUM = ["Age", "Annual_Income", "Spending_Score"]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🛍️ Segmentasi Pelanggan")
st.sidebar.caption("Final Project Data Mining & Visualisasi")
PAGES = [
    "1. Latar Belakang",
    "2. Preprocessing Data",
    "3. Statistik & Visualisasi",
    "4. Feature Selection",
    "5. Pemodelan (Clustering)",
    "6. Evaluasi & Perbandingan",
    "7. Interpretasi (Decision Tree)",
    "8. Prioritas & Potensi Tersembunyi",
    "9. Prediksi Segmen",
    "10. Kesimpulan",
]
page = st.sidebar.radio("Navigasi", PAGES, label_visibility="collapsed")

st.sidebar.divider()
st.sidebar.subheader("⚙️ Pengaturan model")
feat_opt = st.sidebar.selectbox(
    "Fitur clustering",
    ["Pendapatan + Spending Score", "Usia + Pendapatan + Spending Score"],
    help="Hasil terbaik (silhouette tertinggi) diperoleh dari Pendapatan + Spending Score.",
)
FEATURES = ("Annual_Income", "Spending_Score") if feat_opt.startswith("Pendapatan") \
    else ("Age", "Annual_Income", "Spending_Score")
K = st.sidebar.slider("Jumlah cluster (k)", 2, 10, 5,
                      help="k = 5 adalah k optimal (elbow, silhouette, Davies-Bouldin dan BIC).")
st.sidebar.caption(f"Data: {len(df)} pelanggan · {len(FEATURES)} fitur · k = {K}")

# Hasil seluruh metode (dipakai di beberapa halaman)
results = {m: run_clustering(df, FEATURES, m, K) for m in METHOD_NAMES}

# ===========================================================================
# 1. LATAR BELAKANG
# ===========================================================================
if page == PAGES[0]:
    st.title("Identifikasi Segmen Pelanggan Prioritas dan Potensi Tersembunyi pada Pusat Perbelanjaan")
    st.caption("Menggunakan K-Means, Hierarchical Clustering (Ward) dan Gaussian Mixture Model, "
               "diinterpretasikan dengan Decision Tree")

    _lab = run_clustering(df, ("Annual_Income", "Spending_Score"), "kmeans", 5)[0]
    _prof = profile_table(df, _lab)
    _hid = _prof[_prof["Segmen"] == "Hemat Berpenghasilan Tinggi"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah pelanggan", f"{len(df)}")
    c2.metric("Segmen ditemukan", "5")
    if len(_hid):
        c3.metric("Pelanggan potensi tersembunyi", f"{int(_hid['Jumlah'].iloc[0])}",
                  f"{_hid['Proporsi (%)'].iloc[0]:.1f}% dari pelanggan", delta_color="off")
        c4.metric("Rata-rata pendapatan mereka", f"{_hid['Rata-rata Pendapatan (k$)'].iloc[0]:.1f} k$",
                  f"spending score hanya {_hid['Rata-rata Spending Score'].iloc[0]:.1f}", delta_color="off")

    st.subheader("Latar Belakang Permasalahan")
    st.markdown(
        """
Pusat perbelanjaan (*mall*) kini tidak hanya bersaing dengan mall lain, tetapi juga dengan
*e-commerce* yang menawarkan kemudahan belanja dari rumah. Di sisi lain, **anggaran promosi selalu
terbatas**. Memberikan promosi yang sama kepada semua pelanggan (*mass marketing*) membuat anggaran
tersebar ke pelanggan yang sebenarnya tidak akan merespons, sementara pelanggan yang paling berharga
justru tidak mendapat perhatian khusus.

Pertanyaan yang sebenarnya dihadapi pengelola mall bukan sekadar *"siapa pelanggan kita?"*, melainkan:

> **Pelanggan mana yang paling layak diprioritaskan, dan pelanggan mana yang memiliki potensi besar
> tetapi belum tergarap?**

Pelanggan dengan **pendapatan tinggi tetapi tingkat belanja rendah** adalah contoh potensi yang
tersembunyi: mereka mampu membeli, tetapi belum berbelanja di mall. Tanpa analisis data, kelompok ini
sulit dikenali karena dalam laporan penjualan mereka terlihat sama seperti pelanggan biasa.

Data keanggotaan mall berisi **gender, usia, pendapatan tahunan** dan **spending score** (skor 1-100
berdasarkan perilaku belanja), tanpa label kelompok. Karena itu digunakan **unsupervised learning
(analisis cluster)** untuk menemukan segmen yang tersembunyi di dalam data.
"""
    )
    st.subheader("Solusi yang Ditawarkan")
    st.markdown(
        """
Kerangka analisis terdiri dari tiga lapis:

1. **Menemukan segmen** dengan tiga metode clustering yang berbeda pendekatannya, lalu membandingkannya:
   - **K-Means** - berbasis centroid; sederhana dan centroid-nya mudah dijelaskan sebagai "profil rata-rata" segmen.
   - **Hierarchical Clustering (Ward)** - tidak bergantung inisialisasi acak; dendrogram dipakai untuk
     memvalidasi jumlah segmen.
   - **Gaussian Mixture Model (GMM)** - *soft clustering* yang memberi **probabilitas keanggotaan**,
     sehingga dapat menemukan pelanggan "perbatasan" yang paling mudah dipindahkan ke segmen lebih bernilai.
2. **Menjelaskan segmen** dengan **Decision Tree**: label cluster dijadikan target, sehingga diperoleh
   aturan JIKA-MAKA yang mudah dipahami pihak non-statistik.
3. **Menyusun prioritas**: setiap segmen diberi peringkat prioritas dan strategi pemasaran,
   termasuk daftar pelanggan yang menjadi target aktivasi.
"""
    )
    st.subheader("Tujuan Analisis")
    st.markdown(
        """
1. Mendeskripsikan karakteristik pelanggan mall melalui statistika deskriptif dan visualisasi.
2. Menentukan fitur yang relevan dan jumlah segmen optimal.
3. Membandingkan kinerja K-Means, Hierarchical Clustering dan GMM berdasarkan Silhouette,
   Davies-Bouldin dan Calinski-Harabasz Index.
4. Mengidentifikasi **segmen prioritas** dan **segmen berpotensi tersembunyi**, serta pelanggan
   "perbatasan" yang paling mudah ditingkatkan nilainya.
5. Menyusun aturan segmentasi yang mudah ditafsirkan menggunakan Decision Tree.
6. Membangun aplikasi interaktif (Streamlit) untuk eksplorasi dan prediksi segmen pelanggan baru.
"""
    )
    st.subheader("Deskripsi Dataset")
    st.markdown(
        "Sumber: [Kaggle - Mall Customer Segmentation Data]"
        "(https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)"
    )
    st.dataframe(pd.DataFrame({
        "Variabel": ["CustomerID", "Genre (Gender)", "Age", "Annual Income (k$)", "Spending Score (1-100)"],
        "Tipe": ["Nominal (ID)", "Kategorik (nominal)", "Numerik (rasio)", "Numerik (rasio)", "Numerik (interval)"],
        "Keterangan": [
            "ID unik pelanggan",
            "Jenis kelamin pelanggan (Male/Female)",
            "Usia pelanggan (tahun)",
            "Pendapatan tahunan pelanggan dalam ribuan dolar",
            "Skor 1-100 dari mall berdasarkan perilaku dan jumlah belanja",
        ],
    }), hide_index=True, width="stretch")

# ===========================================================================
# 2. PREPROCESSING
# ===========================================================================
elif page == PAGES[1]:
    st.title("Preprocessing Data")

    st.subheader("a. Data mentah")
    st.dataframe(raw, width="stretch", height=260)
    st.caption(f"Ukuran data mentah: {raw.shape[0]} baris × {raw.shape[1]} kolom")

    st.subheader("b. Pemeriksaan kualitas data")
    q = pd.DataFrame({
        "Kolom": raw.columns,
        "Tipe data": raw.dtypes.astype(str).values,
        "Missing value": raw.isna().sum().values,
        "Nilai unik": raw.nunique().values,
    })
    c1, c2 = st.columns([2, 1])
    c1.dataframe(q, hide_index=True, width="stretch")
    c2.metric("Total missing value", int(raw.isna().sum().sum()))
    c2.metric("Baris duplikat", int(raw.duplicated().sum()))
    c2.metric("CustomerID duplikat", int(raw["CustomerID"].duplicated().sum()))
    st.success("Tidak ada missing value maupun data duplikat, sehingga tidak ada baris yang dihapus.")

    st.subheader("c. Deteksi outlier (metode IQR)")
    rows = []
    for col in NUM:
        out, lo, hi = iqr_outliers(df[col])
        rows.append({"Variabel": FEATURE_LABELS[col], "Batas bawah": round(lo, 2),
                     "Batas atas": round(hi, 2), "Jumlah outlier": len(out),
                     "Nilai outlier": ", ".join(map(str, sorted(out.unique()))) or "-"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    fig = go.Figure()
    for i, col in enumerate(NUM):
        fig.add_trace(go.Box(y=df[col], name=FEATURE_LABELS[col], boxpoints="outliers",
                             marker_color=PALETTE[i], line=dict(width=2)))
    show(style(fig, height=380, title="Boxplot variabel numerik", showlegend=False))
    st.info(
        "Terdapat 2 pelanggan dengan pendapatan 137 k$ yang melewati batas atas IQR (132,75 k$). "
        "Nilai tersebut **wajar** (pendapatan tinggi memang mungkin terjadi) dan bukan kesalahan input, "
        "sehingga **tetap dipertahankan** karena justru mewakili segmen berpenghasilan tinggi."
    )

    st.subheader("d. Transformasi data")
    st.markdown(
        """
- **Rename kolom**: `Genre` → `Gender`, `Annual Income (k$)` → `Annual_Income`,
  `Spending Score (1-100)` → `Spending_Score` agar konsisten dan mudah diproses.
- **Encoding**: `Gender` diubah menjadi variabel dummy `Gender_Male` (1 = Male, 0 = Female).
- **Binning (untuk visualisasi)**: `Age_Group` = 18-25, 26-35, 36-45, 46-55, 56-70.
- **Standardisasi (Z-score)**: $z = \\dfrac{x - \\bar{x}}{s}$, karena clustering berbasis jarak
  sangat dipengaruhi skala variabel (usia 18-70 vs pendapatan 15-137).
"""
    )
    scaled = pd.DataFrame(StandardScaler().fit_transform(df[NUM]), columns=[f"z_{c}" for c in NUM])
    clean = pd.concat([df, scaled.round(4)], axis=1)
    st.dataframe(clean, width="stretch", height=260)
    c1, c2 = st.columns(2)
    c1.dataframe(df[NUM].describe().T[["mean", "std"]].round(3).rename(
        columns={"mean": "Mean (asli)", "std": "Std (asli)"}), width="stretch")
    c2.dataframe(scaled.describe().T[["mean", "std"]].round(3).rename(
        columns={"mean": "Mean (z)", "std": "Std (z)"}), width="stretch")

    st.download_button(
        "⬇️ Download dataset bersih (Excel)",
        data=to_excel({"Data_Bersih": clean}),
        file_name="Mall_Customers_Clean.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

# ===========================================================================
# 3. STATISTIK & VISUALISASI
# ===========================================================================
elif page == PAGES[2]:
    st.title("Summary Statistics dan Visualisasi")

    f1, f2 = st.columns(2)
    g_sel = f1.multiselect("Filter gender", ["Female", "Male"], default=["Female", "Male"])
    a_rng = f2.slider("Filter usia", int(df.Age.min()), int(df.Age.max()),
                      (int(df.Age.min()), int(df.Age.max())))
    d = df[df.Gender.isin(g_sel) & df.Age.between(*a_rng)]
    if d.empty:
        st.warning("Tidak ada data untuk filter ini.")
        st.stop()
    st.caption(f"Menampilkan {len(d)} dari {len(df)} pelanggan")

    st.subheader("Statistika deskriptif")
    desc = d[NUM].describe().T
    desc["skewness"] = d[NUM].skew()
    desc["kurtosis"] = d[NUM].kurt()
    desc.index = [FEATURE_LABELS[c] for c in desc.index]
    st.dataframe(desc.round(3), width="stretch")

    st.markdown("**Statistik per gender**")
    g = d.groupby("Gender")[NUM].agg(["mean", "median", "std"]).round(2)
    g.columns = [f"{FEATURE_LABELS[a]} - {b}" for a, b in g.columns]
    st.dataframe(g, width="stretch")

    tab1, tab2, tab3, tab4 = st.tabs(["Distribusi", "Gender & Usia", "Hubungan antar variabel", "Korelasi"])
    with tab1:
        var = st.selectbox("Variabel", NUM, format_func=lambda c: FEATURE_LABELS[c])
        c1, c2 = st.columns(2)
        fig = px.histogram(d, x=var, nbins=20, color_discrete_sequence=[PALETTE[0]],
                           labels={var: FEATURE_LABELS[var]})
        fig.update_traces(marker_line_color="white", marker_line_width=2)
        fig.update_yaxes(title="Frekuensi")
        with c1:
            show(style(fig, title=f"Histogram {FEATURE_LABELS[var]}"))
        fig = px.violin(d, y=var, x="Gender", color="Gender", box=True, points="all",
                        color_discrete_map=GENDER_COLORS, labels={var: FEATURE_LABELS[var]})
        with c2:
            show(style(fig, title=f"{FEATURE_LABELS[var]} per gender"))
    with tab2:
        c1, c2 = st.columns(2)
        gc = d.Gender.value_counts().reset_index()
        gc.columns = ["Gender", "Jumlah"]
        fig = px.bar(gc, x="Gender", y="Jumlah", color="Gender", text="Jumlah",
                     color_discrete_map=GENDER_COLORS)
        fig.update_traces(textposition="outside", textfont_color="#191919")
        with c1:
            show(style(fig, title="Jumlah pelanggan per gender", showlegend=False))
        ag = d.groupby(["Age_Group", "Gender"]).size().reset_index(name="Jumlah")
        fig = px.bar(ag, x="Age_Group", y="Jumlah", color="Gender", barmode="group",
                     color_discrete_map=GENDER_COLORS, labels={"Age_Group": "Kelompok usia"})
        with c2:
            show(style(fig, title="Jumlah pelanggan per kelompok usia"))
        agg = d.groupby("Age_Group")[["Annual_Income", "Spending_Score"]].mean().reset_index()
        c1, c2 = st.columns(2)
        fig = px.bar(agg, x="Age_Group", y="Spending_Score", color_discrete_sequence=[PALETTE[2]],
                     labels={"Age_Group": "Kelompok usia", "Spending_Score": "Rata-rata spending score"},
                     text_auto=".1f")
        with c1:
            show(style(fig, title="Rata-rata spending score per kelompok usia"))
        fig = px.bar(agg, x="Age_Group", y="Annual_Income", color_discrete_sequence=[PALETTE[1]],
                     labels={"Age_Group": "Kelompok usia", "Annual_Income": "Rata-rata pendapatan (k$)"},
                     text_auto=".1f")
        with c2:
            show(style(fig, title="Rata-rata pendapatan per kelompok usia"))
    with tab3:
        c1, c2 = st.columns(2)
        xv = c1.selectbox("Sumbu X", NUM, index=1, format_func=lambda c: FEATURE_LABELS[c])
        yv = c2.selectbox("Sumbu Y", NUM, index=2, format_func=lambda c: FEATURE_LABELS[c])
        fig = px.scatter(d, x=xv, y=yv, color="Gender", symbol="Gender",
                         color_discrete_map=GENDER_COLORS, hover_data=["CustomerID", "Age"],
                         labels={xv: FEATURE_LABELS[xv], yv: FEATURE_LABELS[yv]})
        fig.update_traces(marker=dict(size=10, line=dict(width=1.5, color="white")))
        show(style(fig, height=480, title=f"{FEATURE_LABELS[yv]} vs {FEATURE_LABELS[xv]}"))
        if xv == "Annual_Income" and yv == "Spending_Score":
            st.info("Secara visual terlihat **5 gumpalan** (kiri-atas, kiri-bawah, tengah, kanan-atas, "
                    "kanan-bawah). Ini indikasi awal bahwa data memiliki struktur cluster yang jelas.")
        fig = px.scatter_matrix(d, dimensions=NUM, color="Gender", symbol="Gender",
                                color_discrete_map=GENDER_COLORS,
                                labels={c: FEATURE_LABELS[c] for c in NUM})
        fig.update_traces(diagonal_visible=False, marker=dict(size=6))
        show(style(fig, height=600, title="Scatter matrix"))
    with tab4:
        corr = d[NUM + ["Gender_Male"]].corr()
        lbl = [FEATURE_LABELS[c] for c in corr.columns]
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=lbl, y=lbl, zmin=-1, zmax=1, text=corr.round(3).values,
            texttemplate="%{text}", colorscale=[[0, "#ec4647"], [0.5, "#f2f2f2"], [1, "#257de0"]],
            hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>"))
        show(style(fig, height=480, title="Matriks korelasi Pearson"))
        st.markdown(
            "- Korelasi **Usia - Spending Score** negatif sedang (r ≈ -0,33): pelanggan muda cenderung belanja lebih banyak.\n"
            "- Korelasi **Pendapatan - Spending Score** hampir nol (r ≈ 0,01): hubungannya **tidak linier**, "
            "tetapi membentuk kelompok-kelompok yang jelas sehingga cocok dianalisis dengan clustering.\n"
            "- Gender hampir tidak berkorelasi dengan variabel lain."
        )

# ===========================================================================
# 4. FEATURE SELECTION
# ===========================================================================
elif page == PAGES[3]:
    st.title("Feature Selection dan Feature Extraction")
    st.markdown(
        """
Pemilihan fitur dilakukan dengan mempertimbangkan (1) relevansi bisnis, (2) korelasi dan
perbedaan antar-gender, (3) **statistik Hopkins** untuk mengukur kecenderungan cluster
(*clustering tendency*), dan (4) kualitas cluster (Silhouette) dari beberapa kombinasi fitur.
"""
    )
    st.subheader("a. Pengaruh gender")
    st.markdown("Uji beda rata-rata (Welch t-test) antara pelanggan laki-laki dan perempuan:")
    from scipy import stats
    rows = []
    for col in NUM:
        a, b = df[df.Gender == "Male"][col], df[df.Gender == "Female"][col]
        t, p = stats.ttest_ind(a, b, equal_var=False)
        rows.append({"Variabel": FEATURE_LABELS[col], "Mean Male": round(a.mean(), 2),
                     "Mean Female": round(b.mean(), 2), "t": round(t, 3), "p-value": round(p, 4),
                     "Keputusan (α = 5%)": "Berbeda signifikan" if p < 0.05 else "Tidak berbeda signifikan"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.info("Tidak ada perbedaan signifikan antar-gender, dan Gender bersifat biner sehingga tidak cocok "
            "untuk algoritma berbasis jarak Euclidean. **Gender tidak dimasukkan sebagai fitur clustering**, "
            "tetapi tetap dipakai untuk profiling segmen. CustomerID juga dibuang karena hanya identitas.")

    st.subheader("b. Perbandingan kombinasi fitur")
    combos = {
        "Pendapatan + Spending Score": ("Annual_Income", "Spending_Score"),
        "Usia + Spending Score": ("Age", "Spending_Score"),
        "Usia + Pendapatan": ("Age", "Annual_Income"),
        "Usia + Pendapatan + Spending Score": ("Age", "Annual_Income", "Spending_Score"),
        "Semua (+ Gender)": ("Age", "Annual_Income", "Spending_Score", "Gender_Male"),
    }

    @st.cache_data
    def combo_table(_df):
        out = []
        for name, f in combos.items():
            X = StandardScaler().fit_transform(_df[list(f)])
            best = max(range(2, 11), key=lambda k: silhouette_score(
                X, KMeans(k, n_init=20, random_state=RANDOM_STATE).fit_predict(X)))
            lab = KMeans(best, n_init=20, random_state=RANDOM_STATE).fit_predict(X)
            out.append({"Kombinasi fitur": name, "Jumlah fitur": len(f),
                        "Hopkins": round(hopkins(X), 3), "k terbaik (silhouette)": best,
                        "Silhouette terbaik": round(silhouette_score(X, lab), 3),
                        "Davies-Bouldin": round(davies_bouldin_score(X, lab), 3)})
        return pd.DataFrame(out)

    ct = combo_table(df)
    st.dataframe(ct, hide_index=True, width="stretch")
    fig = px.bar(ct.sort_values("Silhouette terbaik"), x="Silhouette terbaik", y="Kombinasi fitur",
                 orientation="h", text="Silhouette terbaik", color_discrete_sequence=[PALETTE[0]])
    fig.update_traces(textposition="outside", textfont_color="#191919")
    show(style(fig, height=360, title="Silhouette terbaik tiap kombinasi fitur (K-Means)"))
    st.markdown(
        """
**Interpretasi:**
- Statistik Hopkins ≈ 0,7 (> 0,5) pada semua kombinasi menunjukkan data **memiliki kecenderungan membentuk
  cluster** (tidak tersebar acak secara seragam). Nilai Hopkins antar-kombinasi relatif mirip, sehingga
  pemilihan fitur ditentukan oleh kualitas cluster (Silhouette & Davies-Bouldin). Nilai Hopkins yang sedikit
  lebih tinggi pada kombinasi dengan Gender disebabkan variabel biner yang memisahkan data menjadi dua
  "lapisan", bukan karena segmen pelanggan yang bermakna.
- Kombinasi **Pendapatan + Spending Score** menghasilkan Silhouette tertinggi dan Davies-Bouldin
  terendah, sehingga dipilih sebagai **fitur utama** segmentasi. Kedua variabel ini juga paling relevan
  secara bisnis: kemampuan membeli (pendapatan) dan perilaku belanja (spending score).
- Kombinasi tiga variabel (dengan Usia) tetap disediakan di sidebar sebagai pembanding.
"""
    )

    st.subheader("c. Feature extraction - Principal Component Analysis (PCA)")
    Xs = StandardScaler().fit_transform(df[NUM])
    pca = PCA().fit(Xs)
    ev = pd.DataFrame({
        "Komponen": [f"PC{i+1}" for i in range(len(NUM))],
        "Eigenvalue": pca.explained_variance_.round(3),
        "Varians dijelaskan (%)": (pca.explained_variance_ratio_ * 100).round(2),
        "Kumulatif (%)": (np.cumsum(pca.explained_variance_ratio_) * 100).round(2),
    })
    c1, c2 = st.columns(2)
    c1.dataframe(ev, hide_index=True, width="stretch")
    load = pd.DataFrame(pca.components_.T, index=[FEATURE_LABELS[c] for c in NUM],
                        columns=ev["Komponen"]).round(3)
    c1.markdown("**Loading (vektor eigen)**")
    c1.dataframe(load, width="stretch")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=ev["Komponen"], y=ev["Varians dijelaskan (%)"], name="Per komponen",
                         marker_color=PALETTE[0]))
    fig.add_trace(go.Scatter(x=ev["Komponen"], y=ev["Kumulatif (%)"], name="Kumulatif",
                             mode="lines+markers", line=dict(width=2, color=PALETTE[1]),
                             marker=dict(size=9)))
    fig.update_yaxes(title="Varians (%)", range=[0, 105])
    with c2:
        show(style(fig, height=380, title="Scree plot PCA",
                   legend=dict(orientation="h", y=1.08)))
    st.markdown(
        "Ketiga komponen memiliki varians yang relatif seimbang (tidak ada satu komponen yang dominan), "
        "artinya ketiga variabel membawa informasi yang berbeda dan hampir tidak redundan. Karena itu "
        "reduksi dimensi dengan PCA **tidak memberikan keuntungan berarti**; PCA hanya digunakan untuk "
        "**visualisasi 2D** hasil clustering 3 fitur pada halaman Pemodelan."
    )

# ===========================================================================
# 5. PEMODELAN
# ===========================================================================
elif page == PAGES[4]:
    st.title("Analisis dan Pemodelan (Clustering)")
    st.caption(f"Fitur: {', '.join(FEATURE_LABELS[f] for f in FEATURES)} · data distandardisasi (Z-score)")

    st.subheader("a. Penentuan jumlah cluster optimal")
    ks, wcss1 = k_search(df, FEATURES)
    t1, t2, t3, t4 = st.tabs(["Elbow (K-Means)", "Silhouette", "Davies-Bouldin & Calinski-Harabasz",
                              "BIC/AIC (GMM)"])
    with t1:
        x = [1] + ks["k"].tolist()
        y = [wcss1] + ks["WCSS (K-Means)"].tolist()
        fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", line=dict(width=2, color=PALETTE[0]),
                                   marker=dict(size=9), hovertemplate="k=%{x}<br>WCSS=%{y:.2f}<extra></extra>"))
        if len(FEATURES) == 2:
            fig.add_vline(x=5, line_dash="dash", line_color=NEUTRAL, annotation_text="k = 5")
        fig.update_xaxes(title="Jumlah cluster (k)", dtick=1)
        fig.update_yaxes(title="WCSS (within-cluster sum of squares)")
        show(style(fig, title="Metode Elbow"))
        st.caption("Titik siku (elbow) adalah k ketika penurunan WCSS mulai melandai. "
                   "Untuk fitur Pendapatan + Spending Score, siku terlihat pada k = 5.")
    with t2:
        long = ks.melt(id_vars="k", value_vars=["Silhouette K-Means", "Silhouette Hierarchical", "Silhouette GMM"],
                       var_name="Metode", value_name="Silhouette")
        long["Metode"] = long["Metode"].str.replace("Silhouette ", "")
        fig = px.line(long, x="k", y="Silhouette", color="Metode", symbol="Metode", markers=True,
                      color_discrete_sequence=PALETTE[:3])
        fig.update_traces(line=dict(width=2), marker=dict(size=9))
        fig.update_xaxes(title="Jumlah cluster (k)", dtick=1)
        show(style(fig, title="Silhouette score vs k (semakin besar semakin baik)"))
    with t3:
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Scatter(x=ks.k, y=ks["DBI K-Means"], mode="lines+markers",
                                   line=dict(width=2, color=PALETTE[1]), marker=dict(size=9)))
        fig.update_xaxes(title="k", dtick=1)
        fig.update_yaxes(title="Davies-Bouldin Index")
        with c1:
            show(style(fig, title="Davies-Bouldin (semakin kecil semakin baik)"))
        fig = go.Figure(go.Scatter(x=ks.k, y=ks["CH K-Means"], mode="lines+markers",
                                   line=dict(width=2, color=PALETTE[2]), marker=dict(size=9)))
        fig.update_xaxes(title="k", dtick=1)
        fig.update_yaxes(title="Calinski-Harabasz Index")
        with c2:
            show(style(fig, title="Calinski-Harabasz (semakin besar semakin baik)"))
    with t4:
        long = ks.melt(id_vars="k", value_vars=["BIC GMM", "AIC GMM"], var_name="Kriteria", value_name="Nilai")
        fig = px.line(long, x="k", y="Nilai", color="Kriteria", symbol="Kriteria", markers=True,
                      color_discrete_sequence=[PALETTE[0], PALETTE[1]])
        fig.update_traces(line=dict(width=2), marker=dict(size=9))
        fig.update_xaxes(title="Jumlah komponen (k)", dtick=1)
        show(style(fig, title="BIC dan AIC Gaussian Mixture Model (semakin kecil semakin baik)"))
    show_ks = ks.copy()
    best = {
        "Silhouette K-Means": int(ks.loc[ks["Silhouette K-Means"].idxmax(), "k"]),
        "Silhouette Hierarchical": int(ks.loc[ks["Silhouette Hierarchical"].idxmax(), "k"]),
        "Silhouette GMM": int(ks.loc[ks["Silhouette GMM"].idxmax(), "k"]),
        "Davies-Bouldin K-Means": int(ks.loc[ks["DBI K-Means"].idxmin(), "k"]),
        "Calinski-Harabasz K-Means": int(ks.loc[ks["CH K-Means"].idxmax(), "k"]),
        "BIC GMM": int(ks.loc[ks["BIC GMM"].idxmin(), "k"]),
    }
    with st.expander("Tabel lengkap metrik per k"):
        st.dataframe(show_ks.round(3), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame({"Kriteria": best.keys(), "k optimal": [str(v) for v in best.values()]}),
                 hide_index=True, width="stretch")

    st.subheader(f"b. Hasil clustering (k = {K})")
    method = st.radio("Metode", list(METHOD_NAMES), format_func=METHOD_NAMES.get, horizontal=True)
    labels, centers_s, metrics = results[method]
    tmp = df.assign(Cluster=labels)
    centers = tmp.groupby("Cluster")[list(FEATURES)].mean()

    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette", f"{metrics['Silhouette']:.4f}")
    m2.metric("Davies-Bouldin", f"{metrics['Davies-Bouldin']:.4f}")
    m3.metric("Calinski-Harabasz", f"{metrics['Calinski-Harabasz']:.2f}")

    if len(FEATURES) == 2:
        show(cluster_scatter(df, labels, "Annual_Income", "Spending_Score",
                             f"Hasil {METHOD_NAMES[method]}: Pendapatan vs Spending Score", centers))
    else:
        c1, c2 = st.columns(2)
        Xs = StandardScaler().fit_transform(df[list(FEATURES)])
        pcs = PCA(2).fit(Xs)
        P = pcs.transform(Xs)
        pdf = df.assign(PC1=P[:, 0], PC2=P[:, 1])
        with c1:
            show(cluster_scatter(pdf, labels, "PC1", "PC2",
                                 f"Proyeksi PCA ({pcs.explained_variance_ratio_.sum()*100:.1f}% varians)"))
        with c2:
            show(cluster_scatter(df, labels, "Annual_Income", "Spending_Score",
                                 "Pendapatan vs Spending Score", centers))
        fig = go.Figure()
        for c in range(K):
            sub = df[labels == c]
            fig.add_trace(go.Scatter3d(x=sub.Age, y=sub.Annual_Income, z=sub.Spending_Score, mode="markers",
                                       name=f"Cluster {c}", marker=dict(size=5, color=PALETTE[c % 10],
                                                                        symbol=["circle", "square", "diamond", "cross", "x"][c % 5])))
        fig.update_layout(scene=dict(xaxis_title="Usia", yaxis_title="Pendapatan (k$)",
                                     zaxis_title="Spending Score"))
        show(style(fig, height=600, title="Visualisasi 3D cluster"))

    if method == "hier":
        st.markdown("**Dendrogram (Ward linkage)**")
        Xs = StandardScaler().fit_transform(df[list(FEATURES)])
        Z = linkage(Xs, method="ward")
        cut = (Z[-K, 2] + Z[-K + 1, 2]) / 2 if K > 1 else Z[-1, 2]
        fig = ff.create_dendrogram(Xs, linkagefun=lambda x: linkage(x, "ward"),
                                   color_threshold=cut, colorscale=PALETTE)
        fig.add_hline(y=cut, line_dash="dash", line_color="#ec4647",
                      annotation_text=f"Garis potong → {K} cluster")
        fig.update_xaxes(showticklabels=False, title="Pelanggan")
        fig.update_yaxes(title="Jarak (Ward)")
        show(style(fig, height=450, title="Dendrogram Hierarchical Clustering"))

    if method == "gmm":
        Xs = StandardScaler().fit_transform(df[list(FEATURES)])
        g = GaussianMixture(K, n_init=10, random_state=RANDOM_STATE).fit(Xs)
        prob = g.predict_proba(Xs).max(axis=1)
        fig = px.histogram(x=prob, nbins=20, color_discrete_sequence=[PALETTE[6]],
                           labels={"x": "Probabilitas keanggotaan maksimum"})
        fig.update_traces(marker_line_color="white", marker_line_width=2)
        fig.update_yaxes(title="Jumlah pelanggan")
        show(style(fig, height=340, title="Distribusi probabilitas keanggotaan (GMM)"))
        st.caption(f"{(prob > 0.9).mean()*100:.1f}% pelanggan memiliki probabilitas keanggotaan > 0,9 "
                   "(penetapan cluster sangat yakin).")

    st.subheader("c. Silhouette plot per pelanggan")
    Xs = StandardScaler().fit_transform(df[list(FEATURES)])
    sv = silhouette_samples(Xs, labels)
    sdf = pd.DataFrame({"Cluster": labels, "s": sv}).sort_values(["Cluster", "s"]).reset_index(drop=True)
    fig = go.Figure()
    for c in range(K):
        sub = sdf[sdf.Cluster == c]
        fig.add_trace(go.Bar(x=sub.s, y=sub.index, orientation="h", name=f"Cluster {c}",
                             marker_color=PALETTE[c % 10], marker_line_width=0,
                             hovertemplate=f"Cluster {c}<br>s = %{{x:.3f}}<extra></extra>"))
    fig.add_vline(x=sv.mean(), line_dash="dash", line_color="#191919",
                  annotation_text=f"rata-rata = {sv.mean():.3f}")
    fig.update_yaxes(showticklabels=False, title="Pelanggan (diurutkan per cluster)")
    fig.update_xaxes(title="Nilai silhouette")
    show(style(fig, height=460, title="Silhouette plot", bargap=0))
    st.caption(f"Pelanggan dengan silhouette negatif (kemungkinan salah cluster): {(sv < 0).sum()}")

    st.subheader("d. Profil cluster")
    prof = profile_table(df, labels)
    st.dataframe(prof, width="stretch")
    st.download_button("⬇️ Download data + label cluster (Excel)",
                       data=to_excel({"Data_Cluster": tmp, "Profil_Cluster": prof.reset_index()}),
                       file_name=f"Hasil_{method}_k{K}.xlsx")

# ===========================================================================
# 6. EVALUASI
# ===========================================================================
elif page == PAGES[5]:
    st.title("Evaluasi dan Perbandingan Metode")
    st.markdown(
        """
| Metrik | Rentang | Interpretasi |
|---|---|---|
| **Silhouette Coefficient** | -1 s.d. 1 | Semakin besar semakin baik (cluster padat & terpisah) |
| **Davies-Bouldin Index (DBI)** | ≥ 0 | Semakin kecil semakin baik |
| **Calinski-Harabasz Index (CH)** | ≥ 0 | Semakin besar semakin baik |
"""
    )
    comp = pd.DataFrame([{"Metode": METHOD_NAMES[m], **results[m][2]} for m in METHOD_NAMES])
    comp["Rank Silhouette"] = comp["Silhouette"].rank(ascending=False).astype(int)
    comp["Rank DBI"] = comp["Davies-Bouldin"].rank(ascending=True).astype(int)
    comp["Rank CH"] = comp["Calinski-Harabasz"].rank(ascending=False).astype(int)
    comp["Rata-rata Rank"] = comp[["Rank Silhouette", "Rank DBI", "Rank CH"]].mean(axis=1).round(2)
    st.subheader(f"Perbandingan metrik (k = {K})")
    st.dataframe(comp.round(4), hide_index=True, width="stretch")
    best_m = comp.sort_values(["Rata-rata Rank", "Silhouette"], ascending=[True, False]).iloc[0]["Metode"]
    st.success(f"Metode terbaik pada pengaturan ini: **{best_m}** (rata-rata peringkat terkecil).")

    c1, c2, c3 = st.columns(3)
    for col, metric, note in [(c1, "Silhouette", "↑ lebih baik"), (c2, "Davies-Bouldin", "↓ lebih baik"),
                              (c3, "Calinski-Harabasz", "↑ lebih baik")]:
        fig = px.bar(comp, x="Metode", y=metric, text_auto=".3f", color="Metode",
                     color_discrete_sequence=PALETTE[:3])
        fig.update_traces(textfont_color="#191919", textposition="outside")
        with col:
            show(style(fig, height=360, title=f"{metric} ({note})", showlegend=False,
                       xaxis_title=None))

    st.subheader("Kesepakatan antar-metode (Adjusted Rand Index)")
    ms = list(METHOD_NAMES)
    ari = np.array([[adjusted_rand_score(results[a][0], results[b][0]) for b in ms] for a in ms])
    names = [METHOD_NAMES[m] for m in ms]
    fig = go.Figure(go.Heatmap(z=ari, x=names, y=names, zmin=0, zmax=1, text=ari.round(3),
                               texttemplate="%{text}", colorscale=[[0, "#f2f7fd"], [1, "#1b5fb0"]],
                               hovertemplate="%{y} vs %{x}: ARI = %{z:.3f}<extra></extra>"))
    show(style(fig, height=380, title="Adjusted Rand Index antar-metode"))
    st.caption("ARI = 1 berarti dua metode menghasilkan pembagian cluster yang identik; "
               "ARI ≈ 0 berarti kesepakatan setara dengan acak.")

    st.subheader("Perbandingan hasil clustering secara visual")
    cols = st.columns(3)
    for col, m in zip(cols, ms):
        lab = results[m][0]
        fig = cluster_scatter(df, lab, "Annual_Income", "Spending_Score", METHOD_NAMES[m])
        fig.update_layout(height=380, showlegend=False)
        with col:
            show(fig)

    st.subheader("Profil & rekomendasi strategi (K-Means)")
    prof = profile_table(df, results["kmeans"][0])
    st.dataframe(prof, width="stretch")
    long = prof.reset_index()[["Cluster", "Rata-rata Usia", "Rata-rata Pendapatan (k$)",
                               "Rata-rata Spending Score"]].melt(id_vars="Cluster",
                                                                 var_name="Variabel", value_name="Nilai")
    long["Cluster"] = "Cluster " + long["Cluster"].astype(str)
    fig = px.bar(long, x="Variabel", y="Nilai", color="Cluster", barmode="group", text_auto=".0f",
                 color_discrete_sequence=PALETTE[:K])
    fig.update_traces(textfont_color="#191919", textposition="outside")
    show(style(fig, height=420, title="Rata-rata karakteristik tiap cluster", xaxis_title=None))
    for c, r in prof.iterrows():
        with st.expander(f"Cluster {c} - {r['Segmen']}  ({int(r['Jumlah'])} pelanggan, {r['Proporsi (%)']:.1f}%)"):
            st.markdown(
                f"- Rata-rata usia **{r['Rata-rata Usia']:.1f} tahun**, pendapatan **{r['Rata-rata Pendapatan (k$)']:.1f} k$**, "
                f"spending score **{r['Rata-rata Spending Score']:.1f}**, laki-laki **{r['% Laki-laki']:.1f}%**.\n"
                f"- **Rekomendasi:** {recommendation(r['Segmen'])}"
            )

# ===========================================================================
# 7. INTERPRETASI - DECISION TREE
# ===========================================================================
elif page == PAGES[6]:
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.tree import plot_tree
    import matplotlib.pyplot as plt

    st.title("Interpretasi Segmen dengan Decision Tree")
    st.markdown(
        """
Hasil clustering berupa nomor cluster yang sulit dijelaskan ke pihak manajemen. Untuk itu, label
cluster **K-Means** dijadikan **variabel target** dan dilatih sebuah **Decision Tree** dengan
prediktor usia, pendapatan, spending score dan gender. Decision Tree menghasilkan **aturan JIKA-MAKA**
yang menunjukkan variabel apa yang paling menentukan suatu segmen.
"""
    )
    labels = results["kmeans"][0]
    prof = profile_table(df, labels)
    seg_names = prof["Segmen"].to_dict()
    depth = st.slider("Kedalaman maksimum Decision Tree (max_depth)", 2, 6, 3,
                      help="Semakin dalam, semakin akurat tetapi aturannya makin panjang. "
                           "max_depth = 3 sudah cukup akurat dan tetap mudah dibaca.")
    tr, Xte, yte, cv, full = fit_tree(df, labels, depth)
    pred = tr.predict(Xte)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Akurasi data uji (30%)", f"{accuracy_score(yte, pred)*100:.1f}%")
    m2.metric("Akurasi 5-fold CV", f"{cv.mean()*100:.1f}%", f"± {cv.std()*100:.1f}%", delta_color="off")
    m3.metric("Jumlah aturan (daun)", f"{full.get_n_leaves()}")
    m4.metric("Kedalaman", f"{full.get_depth()}")
    st.caption("Akurasi tinggi berarti segmen hasil clustering dapat dijelaskan dengan aturan sederhana. "
               "Model akhir (aturan & gambar di bawah) dilatih ulang dengan seluruh 200 data.")

    st.subheader("a. Aturan segmentasi (JIKA - MAKA)")
    rules = tree_rules(full, seg_names)
    st.dataframe(rules, hide_index=True, width="stretch")

    st.subheader("b. Visualisasi Decision Tree")
    fig_t, ax = plt.subplots(figsize=(max(10, 2.0 * full.get_n_leaves()), 1.8 * (full.get_depth() + 1)))
    plot_tree(full, feature_names=[FEATURE_LABELS[f] for f in DT_FEATURES],
              class_names=[f"C{c}" for c in full.classes_], filled=False, rounded=True,
              impurity=False, proportion=False, fontsize=10, ax=ax)
    # warnai kotak daun sesuai warna cluster
    for txt in ax.texts:
        lines = txt.get_text().split("\n")
        cls_line = [l for l in lines if l.startswith("class = C")]
        if cls_line and txt.get_bbox_patch() is not None:
            c = int(cls_line[0].split("C")[-1])
            txt.get_bbox_patch().set_facecolor(PALETTE[c % 10] + "40")
            txt.get_bbox_patch().set_edgecolor(PALETTE[c % 10])
    st.pyplot(fig_t, width="stretch")
    plt.close(fig_t)
    st.caption("Setiap kotak: aturan pemisah, jumlah sampel, sebaran kelas (value) dan kelas mayoritas (class).")

    c1, c2 = st.columns(2)
    imp = pd.DataFrame({"Variabel": [FEATURE_LABELS[f] for f in DT_FEATURES],
                        "Importance": full.feature_importances_}).sort_values("Importance")
    fig = px.bar(imp, x="Importance", y="Variabel", orientation="h", text_auto=".3f",
                 color_discrete_sequence=[PALETTE[0]])
    fig.update_traces(textfont_color="#191919", textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, max(0.1, imp["Importance"].max() * 1.25)])
    with c1:
        show(style(fig, height=340, title="Feature importance (Gini)", yaxis_title=None))
    cm = confusion_matrix(yte, pred, labels=list(range(K)))
    lbl = [f"C{c}" for c in range(K)]
    fig = go.Figure(go.Heatmap(z=cm, x=lbl, y=lbl, text=cm, texttemplate="%{text}",
                               colorscale=[[0, "#f2f7fd"], [1, "#1b5fb0"]], showscale=False,
                               hovertemplate="Aktual %{y} → Prediksi %{x}: %{z}<extra></extra>"))
    fig.update_xaxes(title="Prediksi Decision Tree")
    fig.update_yaxes(title="Cluster K-Means (aktual)", autorange="reversed")
    with c2:
        show(style(fig, height=340, title="Confusion matrix (data uji)"))

    top = imp.sort_values("Importance", ascending=False)
    st.info(
        f"**Interpretasi:** variabel yang paling menentukan segmen adalah **{top.iloc[0]['Variabel']}** "
        f"(importance {top.iloc[0]['Importance']:.3f}) dan **{top.iloc[1]['Variabel']}** "
        f"({top.iloc[1]['Importance']:.3f}). Usia dan gender tidak dipakai Decision Tree "
        "(importance ≈ 0), sejalan dengan hasil feature selection. Artinya, pengelola mall cukup melihat "
        "**pendapatan** dan **spending score** untuk menentukan segmen seorang pelanggan."
        if top.iloc[2]["Importance"] < 0.01 else
        f"**Interpretasi:** variabel paling menentukan adalah **{top.iloc[0]['Variabel']}**, "
        f"diikuti **{top.iloc[1]['Variabel']}** dan **{top.iloc[2]['Variabel']}**."
    )

# ===========================================================================
# 8. PRIORITAS & POTENSI TERSEMBUNYI
# ===========================================================================
elif page == PAGES[7]:
    st.title("Prioritas Segmen dan Potensi Tersembunyi")
    labels = results["kmeans"][0]
    prof = profile_table(df, labels)
    known = prof["Segmen"].isin(PRIORITY.keys()).all()
    if not known:
        st.warning("Penamaan prioritas dirancang untuk 5 segmen (fitur Pendapatan + Spending Score, k = 5). "
                   "Ubah pengaturan di sidebar untuk melihat hasil utama.")

    st.subheader("a. Peta prioritas segmen")
    pr = prof.reset_index()
    pr["Prioritas"] = [priority_of(s)[0] for s in pr["Segmen"]]
    pr["Aksi"] = [priority_of(s)[1] for s in pr["Segmen"]]
    pr["Alasan"] = [priority_of(s)[2] for s in pr["Segmen"]]
    fig = go.Figure()
    fig.add_hline(y=df.Spending_Score.mean(), line_dash="dot", line_color=NEUTRAL)
    fig.add_vline(x=df.Annual_Income.mean(), line_dash="dot", line_color=NEUTRAL)
    for _, r in pr.iterrows():
        c = int(r["Cluster"])
        fig.add_trace(go.Scatter(
            x=[r["Rata-rata Pendapatan (k$)"]], y=[r["Rata-rata Spending Score"]], mode="markers+text",
            name=f"C{c} - {r['Segmen']}",
            marker=dict(size=28 + r["Jumlah"] * 0.8, color=PALETTE[c % 10], symbol="circle",
                        line=dict(width=2, color="white"), opacity=0.85),
            text=[f"<b>{priority_of(r['Segmen'])[0]}. {r['Aksi']}</b> ({int(r['Jumlah'])} org)"],
            textposition="bottom center",
            textfont=dict(color="#191919", size=12),
            hovertemplate=(f"<b>{r['Segmen']}</b><br>Pendapatan: %{{x:.1f}} k$<br>"
                           "Spending: %{y:.1f}<br>" f"Jumlah: {int(r['Jumlah'])}<extra></extra>")))
    for x, y, t in [(18, 104, "Pendapatan rendah, belanja tinggi"), (140, 104, "Pendapatan tinggi, belanja tinggi"),
                    (18, -4, "Pendapatan rendah, belanja rendah"), (140, -4, "Pendapatan tinggi, belanja rendah")]:
        fig.add_annotation(x=x, y=y, text=t, showarrow=False, font=dict(size=11, color="#666666"),
                           xanchor="left" if x < 50 else "right")
    fig.update_xaxes(title="Rata-rata pendapatan (k$)", range=[10, 145])
    fig.update_yaxes(title="Rata-rata spending score", range=[-10, 110])
    show(style(fig, height=560, title="Ukuran lingkaran = jumlah pelanggan; garis putus = rata-rata keseluruhan",
               legend=dict(orientation="h", yanchor="top", y=-0.15, x=0), margin=dict(l=10, r=10, t=50, b=40)))

    st.dataframe(pr.sort_values("Prioritas")[["Prioritas", "Aksi", "Cluster", "Segmen", "Jumlah",
                                              "Proporsi (%)", "Rata-rata Pendapatan (k$)",
                                              "Rata-rata Spending Score", "Alasan"]],
                 hide_index=True, width="stretch")

    hid = pr[pr["Segmen"] == "Hemat Berpenghasilan Tinggi"]
    prem = pr[pr["Segmen"] == "Premium (Target Utama)"]
    if len(hid) and len(prem):
        h, p = hid.iloc[0], prem.iloc[0]
        st.subheader("b. Potensi tersembunyi: Hemat Berpenghasilan Tinggi vs Premium")
        st.markdown(
            f"Kedua segmen memiliki **pendapatan hampir sama** ({h['Rata-rata Pendapatan (k$)']:.1f} k$ vs "
            f"{p['Rata-rata Pendapatan (k$)']:.1f} k$), tetapi spending score segmen ini hanya "
            f"**{h['Rata-rata Spending Score']:.1f}**, jauh di bawah segmen Premium "
            f"(**{p['Rata-rata Spending Score']:.1f}**), selisih "
            f"**{p['Rata-rata Spending Score'] - h['Rata-rata Spending Score']:.1f} poin**. "
            f"Ada **{int(h['Jumlah'])} pelanggan ({h['Proporsi (%)']:.1f}%)** yang mampu membeli tetapi belum "
            "berbelanja: inilah peluang terbesar untuk meningkatkan pendapatan mall."
        )
        hc, pc = int(h["Cluster"]), int(prem.iloc[0]["Cluster"])
        two = df.assign(Cluster=labels)
        two = two[two.Cluster.isin([hc, pc])].copy()
        two["Segmen"] = two.Cluster.map({hc: "Hemat Berpenghasilan Tinggi", pc: "Premium"})
        cmap = {"Hemat Berpenghasilan Tinggi": PALETTE[hc % 10], "Premium": PALETTE[pc % 10]}
        c1, c2, c3 = st.columns(3)
        for col, v in zip([c1, c2, c3], ["Annual_Income", "Spending_Score", "Age"]):
            fig = px.box(two, x="Segmen", y=v, color="Segmen", points="all", color_discrete_map=cmap,
                         labels={v: FEATURE_LABELS[v]})
            with col:
                show(style(fig, height=360, title=FEATURE_LABELS[v], showlegend=False, xaxis_title=None))
        g_comp = two.groupby("Segmen").agg(Usia=("Age", "mean"), Laki_laki=("Gender_Male", "mean"))
        st.markdown(
            f"**Siapa mereka?** Rata-rata usia segmen ini **{g_comp.loc['Hemat Berpenghasilan Tinggi', 'Usia']:.0f} tahun**, "
            f"lebih tua dari segmen Premium (**{g_comp.loc['Premium', 'Usia']:.0f} tahun**), dengan proporsi laki-laki "
            f"{g_comp.loc['Hemat Berpenghasilan Tinggi', 'Laki_laki']*100:.0f}% (Premium "
            f"{g_comp.loc['Premium', 'Laki_laki']*100:.0f}%). Strategi aktivasi sebaiknya menyesuaikan profil "
            "usia matang: menonjolkan **kualitas, kenyamanan dan nilai**, bukan sekadar diskon atau tren."
        )
        st.markdown(
            """
**Strategi aktivasi yang disarankan:**
- Program membership berjenjang dengan keuntungan nyata (parkir prioritas, lounge, layanan antar).
- Kurasi tenant dan produk berkualitas (*premium lifestyle*, kesehatan, rumah tangga, investasi).
- Event eksklusif berbasis undangan, bukan promo massal.
- Survei singkat untuk mencari tahu alasan rendahnya belanja (belanja online? tenant tidak sesuai?).
"""
        )
        with st.expander(f"Daftar {int(h['Jumlah'])} pelanggan target aktivasi"):
            tgt = df.assign(Cluster=labels)
            tgt = tgt[tgt.Cluster == hc].sort_values("Annual_Income", ascending=False)
            st.dataframe(tgt[["CustomerID", "Gender", "Age", "Annual_Income", "Spending_Score"]],
                         hide_index=True, width="stretch")
            st.download_button("⬇️ Download daftar target (Excel)", to_excel({"Target_Aktivasi": tgt}),
                               "target_aktivasi.xlsx")

    st.subheader("c. Pelanggan \"perbatasan\" (soft clustering GMM)")
    st.markdown(
        "GMM memberi probabilitas seorang pelanggan masuk ke setiap segmen. Pelanggan dengan probabilitas "
        "tertinggi yang **tidak terlalu yakin** berada di perbatasan dua segmen. Mereka paling mudah "
        "dipindahkan dengan sedikit dorongan promosi."
    )
    th = st.slider("Ambang keyakinan (probabilitas tertinggi di bawah nilai ini = perbatasan)",
                   0.50, 0.95, 0.80, 0.05)
    P = gmm_soft(df, FEATURES, K, labels)
    srt = np.argsort(P, axis=1)
    main, sec = srt[:, -1], srt[:, -2]
    pmain, psec = P[np.arange(len(df)), main], P[np.arange(len(df)), sec]
    seg_names = prof["Segmen"].to_dict()
    bd = df.assign(Segmen_utama=[seg_names[m] for m in main], P_utama=pmain.round(3),
                   Segmen_kedua=[seg_names[s] for s in sec], P_kedua=psec.round(3))
    bd = bd[bd.P_utama < th].sort_values("P_utama")
    spend = prof["Rata-rata Spending Score"].to_dict()
    bd["Arah"] = np.where(np.array([spend[s] for s in sec])[bd.index] > np.array([spend[m] for m in main])[bd.index],
                          "⬆️ Peluang naik", "⬇️ Risiko turun")
    k1, k2, k3 = st.columns(3)
    st.caption("⬆️ Peluang naik: segmen kedua memiliki rata-rata spending score lebih tinggi, jadi pelanggan ini "
               "bisa didorong untuk belanja lebih banyak. ⬇️ Risiko turun: segmen kedua belanjanya lebih rendah, "
               "jadi pelanggan ini perlu dijaga agar tidak menurun.")
    k1.metric("Pelanggan perbatasan", f"{len(bd)}")
    k2.metric("Peluang naik segmen", f"{(bd.Arah == '⬆️ Peluang naik').sum()}")
    k3.metric("Risiko turun segmen", f"{(bd.Arah == '⬇️ Risiko turun').sum()}")
    if len(bd):
        st.dataframe(bd[["CustomerID", "Arah", "Segmen_utama", "P_utama", "Segmen_kedua", "P_kedua",
                         "Annual_Income", "Spending_Score", "Age", "Gender"]], hide_index=True, width="stretch")
    st.caption("Catatan: segmen utama di tabel ini mengikuti GMM, sehingga untuk beberapa pelanggan perbatasan "
               "dapat berbeda dengan label K-Means. ")
    st.caption(f"Sebagian besar pelanggan ({(pmain >= th).mean()*100:.1f}%) memiliki probabilitas ≥ {th:.2f}, "
               "artinya segmen yang terbentuk sangat tegas; hanya sedikit pelanggan yang berada di perbatasan.")
    fig = cluster_scatter(df, labels, "Annual_Income", "Spending_Score", "Posisi pelanggan perbatasan")
    if len(bd):
        fig.add_trace(go.Scatter(x=bd.Annual_Income, y=bd.Spending_Score, mode="markers", name="Perbatasan",
                                 marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(width=2.5, color="#191919")),
                                 hovertemplate="Perbatasan<br>Pendapatan %{x}<br>Spending %{y}<extra></extra>"))
    show(fig)

# ===========================================================================
# 9. PREDIKSI
# ===========================================================================
elif page == PAGES[8]:
    st.title("Prediksi Segmen Pelanggan Baru")
    st.caption("Masukkan data pelanggan baru, aplikasi akan menentukan segmennya berdasarkan model yang dilatih.")

    method = st.radio("Model", list(METHOD_NAMES), format_func=METHOD_NAMES.get, horizontal=True)
    c1, c2, c3, c4 = st.columns(4)
    gender = c1.selectbox("Gender", ["Female", "Male"])
    age = c2.number_input("Usia (tahun)", 15, 80, 30)
    inc = c3.number_input("Pendapatan tahunan (k$)", 10, 200, 70)
    sc = c4.slider("Spending score", 1, 100, 75)

    labels, centers_s, _ = results[method]
    scaler = StandardScaler().fit(df[list(FEATURES)])
    new = pd.DataFrame([{"Age": age, "Annual_Income": inc, "Spending_Score": sc}])
    x_new = scaler.transform(new[list(FEATURES)])
    dist = np.linalg.norm(centers_s - x_new, axis=1)
    if method == "gmm":
        Xs = scaler.transform(df[list(FEATURES)])
        g = GaussianMixture(K, n_init=10, random_state=RANDOM_STATE).fit(Xs)
        raw_lab = g.predict(Xs)
        # samakan label GMM mentah dengan label yang sudah diurutkan
        mapping = pd.crosstab(raw_lab, labels).idxmax(axis=1).to_dict()
        proba_raw = g.predict_proba(x_new)[0]
        proba = np.zeros(K)
        for r_, p_ in enumerate(proba_raw):
            proba[mapping[r_]] += p_
        pred = int(np.argmax(proba))
    else:
        pred = int(np.argmin(dist))
        proba = None

    prof = profile_table(df, labels)
    seg = prof.loc[pred, "Segmen"]
    st.divider()
    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Hasil prediksi", f"Cluster {pred}")
        st.markdown(f"### {seg}")
        st.markdown(f"**Rekomendasi strategi:** {recommendation(seg)}")
        if proba is not None:
            st.markdown("**Probabilitas keanggotaan (GMM)**")
            st.dataframe(pd.DataFrame({"Cluster": range(K), "Probabilitas": proba.round(4)}),
                         hide_index=True, width="stretch")
        else:
            st.markdown("**Jarak ke centroid (skala Z)**")
            st.dataframe(pd.DataFrame({"Cluster": range(K), "Jarak": dist.round(4)}),
                         hide_index=True, width="stretch")
        if method == "hier":
            st.caption("Hierarchical clustering tidak memiliki fungsi prediksi bawaan; pelanggan baru "
                       "ditetapkan ke cluster dengan centroid terdekat (nearest centroid).")
    with r2:
        centers = df.assign(Cluster=labels).groupby("Cluster")[["Annual_Income", "Spending_Score"]].mean()
        show(cluster_scatter(df, labels, "Annual_Income", "Spending_Score", "Posisi pelanggan baru",
                             centers, new_point={"Annual_Income": inc, "Spending_Score": sc}))
    tree = fit_tree(df, results["kmeans"][0], 3)[4]
    xrow = pd.DataFrame([{"Age": age, "Annual_Income": inc, "Spending_Score": sc,
                          "Gender_Male": int(gender == "Male")}])[DT_FEATURES]
    path = tree.decision_path(xrow).indices
    steps = []
    for nd in path[:-1]:
        f = DT_FEATURES[tree.tree_.feature[nd]]
        thr = tree.tree_.threshold[nd]
        val = xrow.iloc[0][f]
        steps.append(f"{FEATURE_LABELS[f]} = {val:g} {'≤' if val <= thr else '>'} {thr:.1f}")
    dt_pred = int(tree.predict(xrow)[0])
    st.markdown(f"**Jalur aturan Decision Tree:** {' → '.join(steps)} → **Cluster {dt_pred} "
                f"({profile_table(df, results['kmeans'][0]).loc[dt_pred, 'Segmen']})**")
    if "Age" not in FEATURES:
        st.caption("Catatan: model memakai fitur Pendapatan + Spending Score, jadi usia dan gender "
                   "tidak memengaruhi hasil prediksi (hanya untuk dokumentasi).")

    st.divider()
    st.subheader("Prediksi banyak pelanggan sekaligus (upload CSV)")
    st.caption("Kolom wajib: `Annual_Income`, `Spending_Score` (dan `Age` jika memakai 3 fitur).")
    tmpl = pd.DataFrame({"CustomerID": [201, 202, 203], "Gender": ["Male", "Female", "Female"],
                         "Age": [25, 45, 33], "Annual_Income": [20, 120, 60], "Spending_Score": [85, 15, 50]})
    st.download_button("⬇️ Download template CSV", tmpl.to_csv(index=False), "template_prediksi.csv")
    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        try:
            nd = pd.read_csv(up).rename(columns={"Annual Income (k$)": "Annual_Income",
                                                 "Spending Score (1-100)": "Spending_Score"})
            missing = [f for f in FEATURES if f not in nd.columns]
            if missing:
                st.error(f"Kolom berikut tidak ditemukan: {missing}")
            else:
                Z = scaler.transform(nd[list(FEATURES)])
                D = np.linalg.norm(Z[:, None, :] - centers_s[None, :, :], axis=2)
                nd["Cluster"] = D.argmin(axis=1)
                nd["Segmen"] = nd["Cluster"].map(prof["Segmen"])
                st.dataframe(nd, width="stretch")
                st.download_button("⬇️ Download hasil prediksi", nd.to_csv(index=False), "hasil_prediksi.csv")
        except Exception as e:  # noqa: BLE001
            st.error(f"File tidak dapat dibaca: {e}")

# ===========================================================================
# 10. KESIMPULAN
# ===========================================================================
elif page == PAGES[9]:
    st.title("Kesimpulan")
    F2 = ("Annual_Income", "Spending_Score")
    base = {m: run_clustering(df, F2, m, 5) for m in METHOD_NAMES}
    comp = pd.DataFrame([{"Metode": METHOD_NAMES[m], **base[m][2]} for m in METHOD_NAMES]).round(4)
    lab = base["kmeans"][0]
    prof = profile_table(df, lab)
    km = comp.set_index("Metode").loc["K-Means"]
    tr, Xte, yte, cv, full = fit_tree(df, lab, 3)
    P = gmm_soft(df, F2, 5, lab)
    n_border = int((P.max(axis=1) < 0.8).sum())
    hid = prof[prof["Segmen"] == "Hemat Berpenghasilan Tinggi"].iloc[0]
    prem = prof[prof["Segmen"] == "Premium (Target Utama)"].iloc[0]
    st.caption("Berdasarkan pengaturan utama: fitur Pendapatan + Spending Score, k = 5, Decision Tree max_depth = 3, "
               "ambang perbatasan GMM 0,8.")
    st.markdown(
        f"""
1. **Karakteristik pelanggan.** Data terdiri dari {len(df)} pelanggan ({(df.Gender=='Female').mean()*100:.0f}% perempuan)
   dengan rata-rata usia {df.Age.mean():.1f} tahun, pendapatan {df.Annual_Income.mean():.1f} k$ dan spending score
   {df.Spending_Score.mean():.1f}. Data bersih (tanpa missing value dan duplikat); dua nilai pendapatan 137 k$
   terdeteksi sebagai outlier namun dipertahankan karena wajar. Pelanggan muda cenderung memiliki spending score
   lebih tinggi (r = {df[['Age','Spending_Score']].corr().iloc[0,1]:.2f}), sedangkan pendapatan hampir tidak
   berkorelasi linier dengan spending score (r = {df[['Annual_Income','Spending_Score']].corr().iloc[0,1]:.2f}).
2. **Fitur dan jumlah segmen.** Gender tidak berbeda signifikan pada ketiga variabel numerik sehingga tidak dipakai.
   Kombinasi **Pendapatan + Spending Score** memberi struktur cluster terbaik (Silhouette tertinggi, Davies-Bouldin
   terendah). Elbow, Silhouette (ketiga metode), Davies-Bouldin dan BIC GMM sepakat bahwa jumlah segmen optimal
   adalah **k = 5**; Calinski-Harabasz masih naik sedikit setelah k = 5, tetapi dengan Silhouette yang menurun.
3. **Perbandingan metode.** Ketiga metode menghasilkan segmen yang hampir identik. **K-Means** sedikit unggul
   (Silhouette **{km['Silhouette']:.4f}**, DBI **{km['Davies-Bouldin']:.4f}**, CH **{km['Calinski-Harabasz']:.2f}**)
   dan paling sederhana diterapkan. **GMM** memberi nilai tambah berupa probabilitas keanggotaan: hanya
   **{n_border} pelanggan** yang berada di perbatasan segmen (probabilitas tertinggi < 0,8), menandakan segmen sangat tegas.
4. **Interpretasi dengan Decision Tree.** Decision Tree (max_depth = 3) mampu meniru segmen K-Means dengan akurasi
   **{cv.mean()*100:.1f}%** (5-fold CV) hanya dengan {full.get_n_leaves()} aturan, dan seluruhnya ditentukan oleh
   **pendapatan** dan **spending score**, sehingga segmentasi mudah diterapkan oleh pengelola mall.
5. **Potensi tersembunyi.** Segmen **Hemat Berpenghasilan Tinggi** ({int(hid['Jumlah'])} pelanggan,
   {hid['Proporsi (%)']:.1f}%) memiliki pendapatan setara segmen Premium ({hid['Rata-rata Pendapatan (k$)']:.1f} k$ vs
   {prem['Rata-rata Pendapatan (k$)']:.1f} k$) tetapi spending score hanya {hid['Rata-rata Spending Score']:.1f}
   dibanding {prem['Rata-rata Spending Score']:.1f}. Segmen ini berusia lebih matang (±{hid['Rata-rata Usia']:.0f} tahun)
   dan menjadi **prioritas aktivasi** dengan strategi berbasis kualitas dan nilai.
"""
    )
    st.dataframe(comp, hide_index=True, width="stretch")
    pr = prof.reset_index()
    pr["Prioritas"] = [priority_of(s)[0] for s in pr["Segmen"]]
    items = "\n".join(
        f"   - **Prioritas {int(r['Prioritas'])} - {priority_of(r['Segmen'])[1]}: {r['Segmen']}** "
        f"({int(r['Jumlah'])} pelanggan, {r['Proporsi (%)']:.1f}%). {recommendation(r['Segmen'])}"
        for _, r in pr.sort_values("Prioritas").iterrows())
    st.markdown("6. **Urutan prioritas dan strategi pemasaran:**\n" + items)
    st.markdown(
        """
7. **Deployment.** Seluruh analisis diimplementasikan dalam aplikasi Streamlit ini sehingga pengelola mall dapat
   mengeksplorasi data, membandingkan metode, melihat aturan segmen, mengunduh daftar pelanggan target, dan
   memprediksi segmen pelanggan baru secara interaktif.

**Saran:** penelitian selanjutnya dapat menambahkan variabel perilaku (frekuensi kunjungan, kategori produk,
nilai transaksi riil) dan jumlah data yang lebih besar, serta menguji langsung efektivitas strategi aktivasi
(misalnya melalui A/B testing promosi) pada segmen potensi tersembunyi.
"""
    )
