"""
╔══════════════════════════════════════════════════════════════════╗
║    ML PROJECT DASHBOARD — DSO 1 · DSO 2 · DSO 3 · DSO 4        ║
║        Dataset : Project2029.csv · Marketplace Items           ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGB_OK = True
except ImportError:
    XGB_OK = False

# ══════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="ML Project Dashboard",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════
# GLOBAL CSS — LIGHT MODE
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', 'Segoe UI', sans-serif;
}
.stApp { background: #F0F4F8; color: #1A1A2E; }
#MainMenu, footer, header { visibility: hidden; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #1A1A2E !important;
    border-right: none;
}
[data-testid="stSidebar"] * { color: #E8EAF0 !important; }
[data-testid="stSidebar"] .stRadio label {
    background: rgba(255,255,255,.06);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 6px;
    display: block;
    font-weight: 600;
    font-size: .9rem;
    cursor: pointer;
    border: 1px solid rgba(255,255,255,.08);
    transition: all .2s;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255,255,255,.12);
    border-color: rgba(255,255,255,.2);
}

/* ── Hero ── */
.hero {
    background: linear-gradient(135deg, #1A1A2E 0%, #16213E 50%, #0F3460 100%);
    border-radius: 20px;
    padding: 2.4rem 2.8rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content:''; position:absolute; top:-50px; right:-50px;
    width:220px; height:220px;
    background: radial-gradient(circle, rgba(99,179,237,.15) 0%, transparent 70%);
    border-radius:50%;
}
.hero-tag {
    display:inline-block;
    background:rgba(255,255,255,.1);
    border:1px solid rgba(255,255,255,.18);
    color:rgba(255,255,255,.8);
    border-radius:999px; padding:.2rem .75rem;
    font-size:.72rem; font-weight:700;
    letter-spacing:.7px; text-transform:uppercase;
    margin-bottom:.8rem;
}
.hero-title {
    font-size:2rem; font-weight:800;
    color:#FFFFFF; margin:0 0 .35rem;
    letter-spacing:-.4px;
}
.hero-sub { font-size:.9rem; color:rgba(255,255,255,.6); margin:0; }

/* ── KPI strip ── */
.kpi-grid {
    display:grid; grid-template-columns:repeat(4,1fr);
    gap:.85rem; margin-bottom:1.6rem;
}
.kpi-card {
    background:#FFFFFF; border:1px solid #DDE3EE;
    border-radius:16px; padding:1rem 1.2rem;
    text-align:center;
    box-shadow:0 1px 4px rgba(26,26,46,.06);
    transition: box-shadow .2s;
}
.kpi-card:hover { box-shadow:0 4px 16px rgba(26,26,46,.1); }
.kpi-icon { font-size:1.2rem; margin-bottom:.25rem; }
.kpi-val { font-size:1.65rem; font-weight:800; color:#1A1A2E; line-height:1; }
.kpi-lbl { font-size:.68rem; color:#94A3B8; text-transform:uppercase; letter-spacing:.6px; margin-top:.2rem; }

/* ── Section card ── */
.section-card {
    background:#FFFFFF; border:1px solid #DDE3EE;
    border-radius:16px; padding:1.4rem 1.6rem;
    margin-bottom:1rem;
    box-shadow:0 1px 4px rgba(26,26,46,.05);
}
.section-title {
    font-size:.75rem; font-weight:700; color:#94A3B8;
    text-transform:uppercase; letter-spacing:.8px;
    margin-bottom:1rem;
}

/* ── Inputs ── */
.stNumberInput > div > div > input,
.stSelectbox > div > div {
    background:#F8FAFC !important;
    border:1px solid #DDE3EE !important;
    border-radius:10px !important;
    color:#1A1A2E !important;
    font-family:'DM Sans',sans-serif !important;
}

/* ── Primary button ── */
div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #0F3460, #533483) !important;
    border:none !important; border-radius:12px !important;
    font-size:.95rem !important; font-weight:700 !important;
    padding:.7rem 2rem !important;
    box-shadow:0 4px 14px rgba(15,52,96,.3) !important;
    transition:all .2s !important;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    box-shadow:0 6px 20px rgba(15,52,96,.45) !important;
    transform:translateY(-1px) !important;
}

/* ── Result card ── */
.result-card {
    background:#FFFFFF; border-radius:16px;
    padding:1.8rem 2rem; border:1px solid #DDE3EE;
    text-align:center;
    box-shadow:0 2px 8px rgba(26,26,46,.06);
}

/* ── Progress bar ── */
.progress-container {
    background:#E8ECF4; border-radius:20px;
    height:26px; width:100%; overflow:hidden; margin:8px 0;
}
.progress-bar {
    height:100%; border-radius:20px;
    display:flex; align-items:center; justify-content:center;
    font-weight:700; font-size:13px; color:white;
}

/* ── Status badge ── */
.status-badge {
    display:inline-block; padding:5px 16px;
    border-radius:20px; font-weight:700; font-size:13px;
}

/* ── Info box ── */
.info-box {
    background:#F8FAFC; border-left:4px solid #0F3460;
    border-radius:8px; padding:14px 18px; margin:10px 0;
    color:#1A1A2E;
}

/* ── Metric containers ── */
[data-testid="metric-container"] {
    background:#F8FAFC; border:1px solid #DDE3EE;
    border-radius:12px; padding:14px;
}
[data-testid="metric-container"] label { color:#4B5563 !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color:#0F3460 !important; font-size:1.7rem !important;
}

/* ── Metric table ── */
.metric-table {
    width:100%; border-collapse:collapse; font-size:.87rem;
}
.metric-table th {
    background:#F8FAFC; color:#64748B;
    font-size:.7rem; font-weight:700;
    text-transform:uppercase; letter-spacing:.5px;
    padding:.6rem 1rem; text-align:left;
    border-bottom:2px solid #DDE3EE;
}
.metric-table td {
    padding:.65rem 1rem;
    border-bottom:1px solid #F1F5F9;
    color:#1A1A2E; font-weight:500;
}
.metric-table tr.best-row td { background:#F0FDF4; font-weight:700; }
.metric-table tr.best-row td:first-child { border-left:3px solid #22C55E; }
.star-badge {
    display:inline-flex; align-items:center; gap:.3rem;
    background:#DCFCE7; color:#15803D;
    border-radius:999px; padding:.12rem .55rem;
    font-size:.7rem; font-weight:700;
}
.metric-pill {
    display:inline-block; background:#F1F5F9; color:#334155;
    border-radius:6px; padding:.08rem .45rem;
    font-size:.82rem; font-weight:600;
}

/* ── Channel result ── */
.result-wrap { border-radius:16px; padding:1.8rem 2rem; margin-top:1rem; }
.result-wrap.horeca { background:linear-gradient(135deg,#EFF6FF,#DBEAFE); border:1.5px solid #BFDBFE; }
.result-wrap.retail  { background:linear-gradient(135deg,#FFFBEB,#FEF3C7); border:1.5px solid #FDE68A; }
.result-name { font-size:2.2rem; font-weight:800; line-height:1; margin-bottom:.5rem; }
.result-name.horeca { color:#1D4ED8; }
.result-name.retail  { color:#B45309; }
.result-badge-ch {
    display:inline-flex; align-items:center; gap:.35rem;
    border-radius:999px; padding:.3rem .9rem;
    font-size:.85rem; font-weight:700;
}
.result-badge-ch.horeca { background:#DBEAFE; color:#1D4ED8; }
.result-badge-ch.retail  { background:#FEF3C7; color:#92400E; }
.prob-track { background:rgba(0,0,0,.08); border-radius:999px; height:7px; overflow:hidden; }
.prob-fill { height:100%; border-radius:999px; }
.prob-fill.horeca { background:linear-gradient(90deg,#3B82F6,#6366F1); }
.prob-fill.retail  { background:linear-gradient(90deg,#F59E0B,#EF4444); }

/* ── Alert badges DSO3 ── */
.alert-completed { background:#DCFCE7; color:#15803D; border-radius:12px; padding:10px 20px; font-weight:800; font-size:1.1rem; display:inline-block; }
.alert-ontrack   { background:#DBEAFE; color:#1D4ED8; border-radius:12px; padding:10px 20px; font-weight:800; font-size:1.1rem; display:inline-block; }
.alert-behind    { background:#FEF3C7; color:#92400E; border-radius:12px; padding:10px 20px; font-weight:800; font-size:1.1rem; display:inline-block; }
.alert-critical  { background:#FEE2E2; color:#991B1B; border-radius:12px; padding:10px 20px; font-weight:800; font-size:1.1rem; display:inline-block; }

/* ── Tabs ── */
button[data-baseweb="tab"] { font-weight:600 !important; font-size:.88rem !important; }

/* ── Divider ── */
.divider { height:1px; background:#DDE3EE; margin:1rem 0; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════
CSV_PATH     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Project2029.csv")
HORECA_TYPES = ["Renovation", "Maintenance", "Other"]
RETAIL_TYPES = ["Construction", "Infrastructure", "Innovation"]
PRIMARY      = "#0F3460"
ACCENT       = "#533483"
GRAY         = "#CBD5E1"
GREEN        = "#22C55E"

# ══════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════
@st.cache_resource
def load_data():
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        st.error(f"❌ Fichier introuvable : {CSV_PATH}")
        st.stop()
    for col in ["Hours Spent", "Budget", "Actual Cost", "Progress"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Hours Spent", "Budget", "Actual Cost", "Progress"]).reset_index(drop=True)
    if df["Progress"].max() > 1:
        df["Progress"] = df["Progress"] / 100.0
    # Channel for DSO2
    all_types = HORECA_TYPES + RETAIL_TYPES
    df2 = df[df["Project Type"].isin(all_types)].copy()
    df2["Channel"] = df2["Project Type"].apply(lambda t: 0 if t in HORECA_TYPES else 1)
    return df, df2

# ══════════════════════════════════════════════════════════════════
# DSO 1 — MODELS
# ══════════════════════════════════════════════════════════════════
@st.cache_resource
def train_dso1():
    df, _ = load_data()
    feats  = ["Hours Spent", "Budget", "Actual Cost"]
    X = df[feats].values
    y = df["Progress"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_tr, y_tr)

    svr = Pipeline([("sc", StandardScaler()), ("svr", SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.01))])
    svr.fit(X_tr, y_tr)

    poly = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("sc",   StandardScaler()),
        ("lr",   LinearRegression()),
    ])
    poly.fit(X_tr, y_tr)

    models  = {"Random Forest": rf, "SVR": svr, "Polynomial Regression": poly}
    metrics = {}
    preds   = {}
    for nm, m in models.items():
        yp = np.clip(m.predict(X_te), 0, 1)
        preds[nm]   = (y_te, yp)
        metrics[nm] = {
            "MAE":  round(mean_absolute_error(y_te, yp), 4),
            "RMSE": round(np.sqrt(mean_squared_error(y_te, yp)), 4),
            "R²":   round(r2_score(y_te, yp), 4),
        }
    return models, metrics, preds, feats

# ══════════════════════════════════════════════════════════════════
# DSO 2 — MODELS
# ══════════════════════════════════════════════════════════════════
@st.cache_resource
def train_dso2():
    _, df2 = load_data()
    feats  = ["Hours Spent", "Budget", "Actual Cost", "Progress"]
    X = df2[feats].values
    y = df2["Channel"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    xgb = Pipeline([
        ("sc",  StandardScaler()),
        ("clf", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                               eval_metric="logloss", random_state=42)),
    ])
    xgb.fit(X_tr, y_tr)

    poly = Pipeline([
        ("sc",   StandardScaler()),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("clf",  LogisticRegression(max_iter=1000, random_state=42)),
    ])
    poly.fit(X_tr, y_tr)

    NAME_XGB  = "XGBoost"
    NAME_POLY = "Polynomial Regression"
    models  = {NAME_XGB: xgb, NAME_POLY: poly}
    metrics = {}
    preds   = {}
    for nm, m in models.items():
        yp = m.predict(X_te)
        preds[nm]   = (y_te, yp)
        metrics[nm] = {
            "Accuracy":  round(accuracy_score(y_te, yp), 4),
            "Precision": round(precision_score(y_te, yp, zero_division=0), 4),
            "Recall":    round(recall_score(y_te, yp, zero_division=0), 4),
            "F1":        round(f1_score(y_te, yp, zero_division=0), 4),
        }
    return models, metrics, preds, feats, df2

# ══════════════════════════════════════════════════════════════════
# DSO 3 — MODEL
# ══════════════════════════════════════════════════════════════════
@st.cache_resource
def train_dso3():
    df, _ = load_data()
    feats  = ["Hours Spent", "Budget", "Actual Cost", "Project_Status_enc"]
    le     = LabelEncoder()
    df["Project_Status_enc"] = le.fit_transform(df["Project Status"].astype(str))
    X = df[feats].values
    y = df["Progress"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    model = Pipeline([
        ("sc",  StandardScaler()),
        ("xgb", XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)),
    ])
    model.fit(X_tr, y_tr)

    yp = np.clip(model.predict(X_te), 0, 1)
    metrics = {
        "MAE":  round(mean_absolute_error(y_te, yp), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_te, yp)), 4),
        "R²":   round(r2_score(y_te, yp), 4),
    }
    return model, le, metrics, (y_te, yp), feats

# ══════════════════════════════════════════════════════════════════
# DSO 4 — MODEL (Marketplace Recommendation)
# ══════════════════════════════════════════════════════════════════
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@st.cache_resource
def train_dso4():
    """Marketplace recommendation system using Content-Based Filtering - Artisan Construction Products"""
    np.random.seed(42)
    
    # Generate artisan building construction items
    categories = ["Stone & Masonry", "Custom Woodwork", "Decorative Tiles", "Metalwork & Hardware", "Architectural Elements"]
    brands = ["BuildCraft Studio", "MasonArtisan", "TimberWorks", "StoneArt Construction", "IronForge Design", "TileArtisan", "Heritage Build"]
    
    items_data = {
        'name': [
            'Hand-Carved Stone Lintel', 'Custom Decorative Tiles Set', 'Hand-Forged Door Hardware', 'Artisan Wooden Door Frame',
            'Handcrafted Brick Pattern', 'Custom Stone Column Base', 'Hand-Painted Ceramic Wall Tiles', 'Artisan Metal Gate',
            'Hand-Carved Wooden Mantle', 'Custom Slate Cladding', 'Hand-Beaten Copper Roof Trim', 'Decorative Plaster Molding',
            'Artisan Stained Glass Window', 'Hand-Sculpted Stone Gargoyle', 'Custom Wrought Iron Balcony', 'Hand-Glazed Floor Tiles',
            'Carved Stone Archway', 'Custom Wooden Ceiling Beam', 'Hand-Forged Metal Staircase Railing', 'Artisan Marble Flooring'
        ],
        'category': ['Stone & Masonry']*4 + ['Custom Woodwork']*4 + ['Decorative Tiles']*4 + ['Metalwork & Hardware']*4 + ['Architectural Elements']*4,
        'brand': np.random.choice(brands, 20).tolist(),
        'price': np.random.uniform(150, 3500, 20).round(2),
        'rating': np.random.uniform(4.3, 5.0, 20).round(1),
        'reviews': np.random.randint(20, 350, 20),
        'description': [
            'Hand-carved stone lintel with traditional architectural design for doorways and windows',
            'Set of 20 custom decorative ceramic tiles, hand-painted with unique patterns for accent walls',
            'Hand-forged door hardware including hinges, handles and lock plate, solid iron construction',
            'Custom wooden door frame with traditional mortise and tenon joinery, premium hardwood',
            'Handcrafted brick pattern layout design featuring intricate masonry arrangement for facades',
            'Custom cut stone column base with hand-finished detailing, suitable for load-bearing walls',
            'Hand-painted ceramic wall tiles with traditional motifs, food-safe and weatherproof glaze',
            'Artisan metal gate with hand-forged details and ornamental design, customizable dimensions',
            'Hand-carved wooden mantle piece with traditional details, ready for fireplace installation',
            'Custom slate cladding panels, naturally split and hand-finished for exterior wall cladding',
            'Hand-beaten copper roof trim and gutters with traditional craftsmanship and patina finish',
            'Decorative plaster molding with intricate hand-carved patterns for ceiling and wall accents',
            'Artisan stained glass window with traditional lead-came technique, custom color combinations',
            'Hand-sculpted stone gargoyle for architectural ornamentation and water drainage management',
            'Custom wrought iron balcony railing with hand-forged scrollwork and ornamental details',
            'Hand-glazed ceramic floor tiles with slip-resistant finish, perfect for wet areas',
            'Carved stone archway with custom dimensions, traditional architectural styling and finish',
            'Custom wooden ceiling beam, hand-hewn from reclaimed or premium timber, load-tested',
            'Hand-forged metal staircase railing with custom design, safety-tested for residential use',
            'Artisan marble flooring with hand-cut tiles, sealed and finished for high-traffic areas'
        ]
    }
    
    items_df = pd.DataFrame(items_data)
    
    # TF-IDF vectorization for content-based filtering
    def build_item_profile(row):
        """Combine all text features for TF-IDF"""
        parts = []
        for val in [row['name'], row['category'], row['brand'], row['description']]:
            if pd.notna(val):
                parts.append(str(val))
        return ' '.join(parts)
    
    items_df['profile'] = items_df.apply(build_item_profile, axis=1)
    
    tfidf = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=1, max_features=100)
    tfidf_matrix = tfidf.fit_transform(items_df['profile'])
    
    # Compute cosine similarity
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    metrics = {
        "items": len(items_df),
        "categories": items_df['category'].nunique(),
        "avg_rating": items_df['rating'].mean()
    }
    
    return (cosine_sim, tfidf), items_df, metrics

def get_recommendations_dso4(item_name, model, items_df, n=5):
    """Get recommendations for a selected item"""
    cosine_sim, _ = model
    
    try:
        idx = items_df[items_df['name'] == item_name].index[0]
    except IndexError:
        return pd.DataFrame()
    
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:n]
    
    rec_indices = [s[0] for s in sim_scores]
    rec_scores = [s[1] for s in sim_scores]
    
    result = items_df.iloc[rec_indices].copy()
    result['similarity'] = rec_scores
    
    return result[['name', 'category', 'brand', 'price', 'rating', 'reviews', 'description', 'similarity']]

def get_emoji_by_category(cat):
    """Return emoji for artisan construction product category"""
    emojis = {
        'Stone & Masonry': '🪨',
        'Custom Woodwork': '🪵',
        'Decorative Tiles': '🟦',
        'Metalwork & Hardware': '⚙️',
        'Architectural Elements': '🏛️'
    }
    return emojis.get(cat, '🏗️')

# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════
def fig_light(w=8, h=4.5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.tick_params(colors="#1A1A2E")
    for sp in ax.spines.values():
        sp.set_edgecolor("#DDE3EE")
    return fig, ax

def color_progress(v):
    if v < 0.4:   return "#F38BA8"
    if v <= 0.7:  return "#FAB387"
    return "#A6E3A1"

def status_label(v, status=""):
    if status == "Completed" or v >= 1.0: return "✅ COMPLETED", "#DCFCE7", "#15803D"
    if v >= 0.7:  return "🔵 ON TRACK",  "#DBEAFE",  "#1D4ED8"
    if v >= 0.4:  return "🟡 BEHIND",    "#FEF3C7",  "#92400E"
    return "🔴 CRITICAL", "#FEE2E2", "#991B1B"

def progress_html(v):
    pct = min(max(v * 100, 0), 100)
    c   = color_progress(v)
    return f"""
    <div class="progress-container">
        <div class="progress-bar" style="width:{pct:.1f}%;background:{c};">{pct:.1f}%</div>
    </div>"""

def draw_cm(ax, y_true, y_pred, title):
    cm     = confusion_matrix(y_true, y_pred)
    labels = ["Horeca", "Retail"]
    n      = len(labels)
    vmax   = cm.max() if cm.max() > 0 else 1
    cmap   = plt.cm.Blues
    for i in range(n):
        for j in range(n):
            val   = cm[i, j]
            color = cmap(val / vmax)
            ax.add_patch(plt.Rectangle((j, n-1-i), 1, 1, color=color))
            tc = "white" if val/vmax > 0.55 else "#1A1A2E"
            ax.text(j+.5, n-.5-i, str(val), ha="center", va="center",
                    fontsize=14, fontweight="bold", color=tc)
    ax.set_xlim(0, n); ax.set_ylim(0, n)
    ax.set_xticks([x+.5 for x in range(n)])
    ax.set_yticks([y+.5 for y in range(n)])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels(labels[::-1], fontsize=9)
    ax.set_xlabel("Predicted", fontsize=9, color="#64748B")
    ax.set_ylabel("Actual",    fontsize=9, color="#64748B")
    ax.set_title(title, fontsize=10, fontweight="700", pad=8)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)

# ══════════════════════════════════════════════════════════════════
# SIDEBAR — DSO SELECTOR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1.2rem 0 1rem;">
        <div style="font-size:2rem;">🚀</div>
        <div style="font-size:1rem;font-weight:800;color:#FFFFFF;letter-spacing:-.3px;">ML Dashboard</div>
        <div style="font-size:.72rem;color:rgba(255,255,255,.45);margin-top:.2rem;">Project2029 · 3 DSOs</div>
    </div>
    <hr style="border-color:rgba(255,255,255,.1);margin:.5rem 0 1rem;">
    """, unsafe_allow_html=True)

    dso = st.radio(
        "Navigation",
        ["DSO 1 — Prédiction Avancement", "DSO 2 — Segmentation Horeca/Retail", "DSO 3 — API Prédiction Alertes", "DSO 4 — Marketplace Recommandation"],
        label_visibility="collapsed",
    )

    st.markdown("""
    <hr style="border-color:rgba(255,255,255,.1);margin:1rem 0 .8rem;">
    <div style="font-size:.7rem;color:rgba(255,255,255,.35);text-align:center;">
        Project2029.csv · Streamlit · sklearn · XGBoost
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# DSO 1
# ══════════════════════════════════════════════════════════════════
if dso == "DSO 1 — Prédiction Avancement":

    models1, metrics1, preds1, feats1 = train_dso1()
    df1, _ = load_data()

    # Hero
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">DSO 1 · Régression</div>
        <div class="hero-title">Prédiction de l'Avancement des Projets</div>
        <div class="hero-sub">Random Forest · SVR · Polynomial Regression · Dataset Project2029</div>
    </div>""", unsafe_allow_html=True)

    # KPIs
    best_r2   = max(v["R²"] for v in metrics1.values())
    best_name = max(metrics1, key=lambda k: metrics1[k]["R²"])
    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-icon">📋</div><div class="kpi-val">{len(df1)}</div><div class="kpi-lbl">Projets</div></div>
        <div class="kpi-card"><div class="kpi-icon">🎯</div><div class="kpi-val" style="color:{PRIMARY}">{df1['Progress'].mean():.1%}</div><div class="kpi-lbl">Avancement Moyen</div></div>
        <div class="kpi-card"><div class="kpi-icon">🏆</div><div class="kpi-val" style="color:#22C55E">{best_r2:.3f}</div><div class="kpi-lbl">Meilleur R²</div></div>
        <div class="kpi-card"><div class="kpi-icon">🤖</div><div class="kpi-val" style="font-size:1rem;padding-top:.3rem">{best_name}</div><div class="kpi-lbl">Meilleur Modèle</div></div>
    </div>""", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🔮 Prédiction", "📊 Comparaison des Modèles", "📈 Visualisation"])

    # ── Tab 1 : Prédiction ──────────────────────────────────────
    with t1:
        st.markdown("<br>", unsafe_allow_html=True)
        col_in, col_out = st.columns([1, 1], gap="large")

        with col_in:
            st.markdown("#### ⚙️ Paramètres du Projet")
            hours = st.number_input("⏱️ Hours Spent", min_value=0.0, max_value=float(df1["Hours Spent"].max()), value=float(df1["Hours Spent"].mean()), step=1.0, format="%.1f")
            budget = st.number_input("💰 Budget ($)", min_value=0.0, max_value=float(df1["Budget"].max()), value=float(df1["Budget"].mean()), step=100.0, format="%.0f")
            cost = st.number_input("📉 Actual Cost ($)", min_value=0.0, max_value=float(df1["Budget"].max()), value=float(df1["Actual Cost"].mean()), step=100.0, format="%.0f")
            st.markdown("#### 🤖 Modèle")
            m_sel = st.selectbox("Choisir un modèle", list(models1.keys()))

        with col_out:
            st.markdown("#### 📊 Résultat")
            pred_val = float(np.clip(models1[m_sel].predict(np.array([[hours, budget, cost]]))[0], 0, 1))
            c = color_progress(pred_val)
            stxt, sbg, stc = status_label(pred_val)
            st.markdown(f"""
            <div class="result-card">
                <div style="font-size:3.2rem;font-weight:800;color:{c};margin-bottom:6px;">{pred_val:.1%}</div>
                <div style="color:#64748B;font-size:.9rem;margin-bottom:14px;">Progression estimée du projet</div>
                {progress_html(pred_val)}
                <div style="margin-top:14px;">
                    <span class="status-badge" style="background:{sbg};color:{stc};">{stxt}</span>
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("#### 📐 Métriques du modèle")
            m = metrics1[m_sel]
            c1, c2, c3 = st.columns(3)
            c1.metric("MAE",  m["MAE"])
            c2.metric("RMSE", m["RMSE"])
            c3.metric("R²",   m["R²"])

            st.markdown(f"""
            <div class="info-box">
                <b>Modèle :</b> {m_sel}<br>
                <b>Hours Spent :</b> {hours:.1f} h<br>
                <b>Budget :</b> ${budget:,.0f}<br>
                <b>Actual Cost :</b> ${cost:,.0f}
            </div>""", unsafe_allow_html=True)

    # ── Tab 2 : Comparaison ──────────────────────────────────────
    with t2:
        st.markdown("<br>", unsafe_allow_html=True)
        df_m = pd.DataFrame([{"Modèle": k, **v} for k, v in metrics1.items()])
        best_idx = int(df_m["R²"].idxmax())

        col_tbl, col_chart = st.columns([5, 4], gap="large")
        with col_tbl:
            rows_html = ""
            for i, row in df_m.iterrows():
                rc = "best-row" if i == best_idx else ""
                star = '<span class="star-badge">⭐ Best</span>' if i == best_idx else ""
                rows_html += f"""<tr class="{rc}">
                    <td>{row['Modèle']} {star}</td>
                    <td><span class="metric-pill">{row['MAE']:.4f}</span></td>
                    <td><span class="metric-pill">{row['RMSE']:.4f}</span></td>
                    <td><span class="metric-pill">{row['R²']:.4f}</span></td>
                </tr>"""
            st.markdown(f"""
            <div class="section-card" style="padding:0;overflow:hidden;">
            <table class="metric-table">
                <thead><tr><th>Modèle</th><th>MAE</th><th>RMSE</th><th>R²</th></tr></thead>
                <tbody>{rows_html}</tbody>
            </table></div>""", unsafe_allow_html=True)

        with col_chart:
            fig, ax = fig_light(5, 3)
            colors = [GREEN if i == best_idx else GRAY for i in range(len(df_m))]
            bars = ax.bar(df_m["Modèle"], df_m["R²"], color=colors, width=0.45)
            ax.set_ylim(0, 1.15); ax.set_ylabel("R²"); ax.set_title("Comparaison R²", fontweight="700")
            ax.grid(axis="y", color="#DDE3EE", linestyle="--", alpha=.5)
            for b, v, i in zip(bars, df_m["R²"], range(len(df_m))):
                lbl = f"{'🏆 ' if i==best_idx else ''}{v:.4f}"
                ax.text(b.get_x()+b.get_width()/2, b.get_height()+.01, lbl, ha="center", fontsize=9, fontweight="700")
            ax.set_xticklabels(df_m["Modèle"], rotation=10, ha="right", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

    # ── Tab 3 : Visualisation ────────────────────────────────────
    with t3:
        st.markdown("<br>", unsafe_allow_html=True)
        col_sc, col_fi = st.columns(2, gap="large")

        with col_sc:
            st.markdown("#### 🎯 Réel vs Prédit")
            m_vis = st.selectbox("Modèle", list(models1.keys()), key="dso1_vis")
            y_te, y_pr = preds1[m_vis]
            fig, ax = fig_light(6, 5)
            ax.scatter(y_te, y_pr, color=PRIMARY, alpha=.7, s=55, edgecolors="#0F3460", linewidths=.5, zorder=3)
            mn, mx = min(y_te.min(), y_pr.min())-.05, max(y_te.max(), y_pr.max())+.05
            ax.plot([mn,mx],[mn,mx], color="#EF4444", linestyle="--", lw=2, zorder=2, label="Parfait")
            ax.set_xlabel("Réel"); ax.set_ylabel("Prédit")
            ax.set_title(f"Réel vs Prédit — {m_vis}", fontweight="700")
            ax.legend(); ax.grid(color="#DDE3EE", linestyle="--", alpha=.4)
            r2v = metrics1[m_vis]["R²"]
            ax.text(.05,.92,f"R²={r2v:.4f}", transform=ax.transAxes, color="#16A34A",
                    fontsize=10, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=.3", facecolor="#F8FAFC", edgecolor="#DDE3EE"))
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        with col_fi:
            st.markdown("#### 🌲 Feature Importance — Random Forest")
            rf_m = models1["Random Forest"]
            imp  = rf_m.feature_importances_
            idx  = np.argsort(imp)
            fig, ax = fig_light(6, 5)
            bar_c = [GREEN if i == idx[-1] else "#93C5FD" for i in idx]
            bars  = ax.barh([feats1[i] for i in idx], imp[idx], color=bar_c, height=.45)
            for b, v in zip(bars, imp[idx]):
                ax.text(v+.005, b.get_y()+b.get_height()/2, f"{v:.3f}", va="center", fontsize=9, fontweight="600")
            ax.set_xlabel("Importance"); ax.set_title("Feature Importance", fontweight="700")
            ax.grid(axis="x", color="#DDE3EE", linestyle="--", alpha=.4)
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

# ══════════════════════════════════════════════════════════════════
# DSO 2
# ══════════════════════════════════════════════════════════════════
elif dso == "DSO 2 — Segmentation Horeca/Retail":

    if not XGB_OK:
        st.error("❌ XGBoost requis. `pip install xgboost`"); st.stop()

    models2, metrics2, preds2, feats2, df2 = train_dso2()
    NAME_XGB, NAME_POLY = "XGBoost", "Polynomial Regression"

    n_h = int((df2["Channel"]==0).sum())
    n_r = int((df2["Channel"]==1).sum())
    best_acc = max(v["Accuracy"] for v in metrics2.values())

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">DSO 2 · Classification</div>
        <div class="hero-title">Segmentation Clients : Horeca & Retail</div>
        <div class="hero-sub">XGBoost · Polynomial Regression · Dataset Project2029</div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-icon">📋</div><div class="kpi-val">{len(df2)}</div><div class="kpi-lbl">Projets</div></div>
        <div class="kpi-card"><div class="kpi-icon">🟦</div><div class="kpi-val" style="color:#3B82F6">{n_h}</div><div class="kpi-lbl">Horeca</div></div>
        <div class="kpi-card"><div class="kpi-icon">🟧</div><div class="kpi-val" style="color:#F59E0B">{n_r}</div><div class="kpi-lbl">Retail</div></div>
        <div class="kpi-card"><div class="kpi-icon">🎯</div><div class="kpi-val" style="color:#22C55E">{best_acc:.1%}</div><div class="kpi-lbl">Meilleure Accuracy</div></div>
    </div>""", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🔮 Prédiction", "📊 Comparaison des Modèles", "📈 Visualisation"])

    # ── Tab 1 ───────────────────────────────────────────────────
    with t1:
        st.markdown("<br>", unsafe_allow_html=True)
        _, center, _ = st.columns([1, 5, 1])
        with center:
            col_a, col_b = st.columns(2, gap="large")
            with col_a:
                hours2   = st.number_input("⏱️ Hours Spent",  min_value=0.0, value=19.0, step=1.0, format="%.1f", key="d2h")
                budget2  = st.number_input("💰 Budget ($)",   min_value=0.0, value=5600.0, step=100.0, format="%.0f", key="d2b")
            with col_b:
                cost2    = st.number_input("📉 Actual Cost ($)", min_value=0.0, value=1700.0, step=100.0, format="%.0f", key="d2c")
                prog2    = st.number_input("📊 Progress (0–1)", min_value=0.0, max_value=1.0, value=0.63, step=0.01, format="%.2f", key="d2p")

            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            m2_sel = st.selectbox("🤖 Modèle", list(models2.keys()), key="d2m")
            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("🔮 Prédire le Segment", use_container_width=True, type="primary", key="d2btn"):
                pipe2 = models2[m2_sel]
                Xnew  = np.array([[hours2, budget2, cost2, prog2]])
                cls2  = int(pipe2.predict(Xnew)[0])
                proba2= float(pipe2.predict_proba(Xnew)[0][cls2]) * 100
                label2= "Horeca" if cls2 == 0 else "Retail"
                ck    = "horeca" if cls2 == 0 else "retail"
                icon2 = "🟦" if cls2 == 0 else "🟧"
                st.markdown(f"""
                <div class="result-wrap {ck}">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:1.2rem;">
                        <div>
                            <div style="font-size:.7rem;font-weight:700;letter-spacing:.7px;text-transform:uppercase;color:{'#3B82F6' if ck=='horeca' else '#F59E0B'};margin-bottom:.3rem;">Segment Prédit</div>
                            <div class="result-name {ck}">{label2}</div>
                            <span class="result-badge-ch {ck}">{icon2} {label2}</span>
                        </div>
                        <div style="min-width:150px;">
                            <div style="font-size:.7rem;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.5px;margin-bottom:.35rem;">Confiance</div>
                            <div style="font-size:1.9rem;font-weight:800;color:{'#2563EB' if ck=='horeca' else '#D97706'};">{proba2:.1f}%</div>
                            <div class="prob-track"><div class="prob-fill {ck}" style="width:{proba2}%"></div></div>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)

    # ── Tab 2 ───────────────────────────────────────────────────
    with t2:
        st.markdown("<br>", unsafe_allow_html=True)
        df_m2    = pd.DataFrame([{"Modèle": k, **v} for k, v in metrics2.items()])
        best_i2  = int(df_m2["Accuracy"].idxmax())

        col_tbl2, col_chart2 = st.columns([5, 4], gap="large")
        with col_tbl2:
            rows2 = ""
            for i, row in df_m2.iterrows():
                rc = "best-row" if i == best_i2 else ""
                star = '<span class="star-badge">⭐ Best</span>' if i == best_i2 else ""
                rows2 += f"""<tr class="{rc}">
                    <td>{row['Modèle']} {star}</td>
                    <td><span class="metric-pill">{row['Accuracy']:.4f}</span></td>
                    <td><span class="metric-pill">{row['Precision']:.4f}</span></td>
                    <td><span class="metric-pill">{row['Recall']:.4f}</span></td>
                    <td><span class="metric-pill">{row['F1']:.4f}</span></td>
                </tr>"""
            st.markdown(f"""
            <div class="section-card" style="padding:0;overflow:hidden;">
            <table class="metric-table">
                <thead><tr><th>Modèle</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
                <tbody>{rows2}</tbody>
            </table></div>""", unsafe_allow_html=True)

        with col_chart2:
            fig, ax = fig_light(5, 3)
            c2 = [GREEN if i == best_i2 else GRAY for i in range(len(df_m2))]
            bars2 = ax.barh(df_m2["Modèle"], df_m2["Accuracy"], color=c2, height=.38)
            ax.set_xlim(0, 1.18)
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
            ax.set_xlabel("Accuracy"); ax.set_title("Comparaison Accuracy", fontweight="700")
            ax.grid(axis="x", color="#DDE3EE", linestyle="--", alpha=.5)
            for b, v, i in zip(bars2, df_m2["Accuracy"], range(len(df_m2))):
                ax.text(b.get_width()+.01, b.get_y()+b.get_height()/2,
                        f"{'⭐ ' if i==best_i2 else ''}{v:.2%}", va="center", fontsize=9, fontweight="700")
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    # ── Tab 3 ───────────────────────────────────────────────────
    with t3:
        st.markdown("<br>", unsafe_allow_html=True)
        col_cm2, col_fi2 = st.columns(2, gap="large")

        with col_cm2:
            st.markdown("#### 🔲 Matrices de Confusion")
            for nm, res in preds2.items():
                fig, ax = fig_light(4.5, 3.6)
                draw_cm(ax, res[0], res[1], nm)
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        with col_fi2:
            st.markdown("#### 🌲 Feature Importance — XGBoost")
            try:
                xgb_clf = models2[NAME_XGB].named_steps["clf"]
                imp2    = xgb_clf.feature_importances_
                df_fi2  = pd.DataFrame({"Feature": feats2, "Importance": imp2}).sort_values("Importance")
                fig, ax = fig_light(5, 4)
                bar_c2  = [GREEN if v == df_fi2["Importance"].max() else "#93C5FD" for v in df_fi2["Importance"]]
                ax.barh(df_fi2["Feature"], df_fi2["Importance"], color=bar_c2, height=.38)
                for i, v in enumerate(df_fi2["Importance"]):
                    ax.text(v+.002, i, f"{v:.3f}", va="center", fontsize=9, fontweight="600")
                ax.set_xlabel("Importance"); ax.set_title("Feature Importance", fontweight="700")
                ax.grid(axis="x", color="#DDE3EE", linestyle="--", alpha=.4)
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)
            except Exception as e:
                st.info(f"Unavailable: {e}")

# ══════════════════════════════════════════════════════════════════
# DSO 3
# ══════════════════════════════════════════════════════════════════
elif dso == "DSO 3 — API Prédiction Alertes":

    if not XGB_OK:
        st.error("❌ XGBoost requis. `pip install xgboost`"); st.stop()

    model3, le3, metrics3, preds3, feats3 = train_dso3()
    df3, _ = load_data()

    VALID_STATUSES = ["Behind", "Completed", "On Hold", "On Track"]

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">DSO 3 · API Prédiction</div>
        <div class="hero-title">Prédiction & Système d'Alertes Projets</div>
        <div class="hero-sub">XGBoost Regressor · Project Status · Alertes automatiques</div>
    </div>""", unsafe_allow_html=True)

    best_r2_3 = metrics3["R²"]
    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-icon">📋</div><div class="kpi-val">{len(df3)}</div><div class="kpi-lbl">Projets</div></div>
        <div class="kpi-card"><div class="kpi-icon">🎯</div><div class="kpi-val" style="color:{PRIMARY}">{metrics3['R²']:.3f}</div><div class="kpi-lbl">R² Score</div></div>
        <div class="kpi-card"><div class="kpi-icon">📉</div><div class="kpi-val" style="color:#F59E0B">{metrics3['MAE']:.4f}</div><div class="kpi-lbl">MAE</div></div>
        <div class="kpi-card"><div class="kpi-icon">📊</div><div class="kpi-val" style="color:#22C55E">{metrics3['RMSE']:.4f}</div><div class="kpi-lbl">RMSE</div></div>
    </div>""", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🔮 Prédiction & Alerte", "📊 Performances", "📈 Visualisation"])

    # ── Tab 1 ───────────────────────────────────────────────────
    with t1:
        st.markdown("<br>", unsafe_allow_html=True)
        _, center3, _ = st.columns([1, 5, 1])
        with center3:
            col3a, col3b = st.columns(2, gap="large")
            with col3a:
                h3 = st.number_input("⏱️ Hours Spent",    min_value=0.0, value=19.0, step=1.0, format="%.1f", key="d3h")
                b3 = st.number_input("💰 Budget ($)",     min_value=0.0, value=5600.0, step=100.0, format="%.0f", key="d3b")
            with col3b:
                c3 = st.number_input("📉 Actual Cost ($)", min_value=0.0, value=1700.0, step=100.0, format="%.0f", key="d3c")
                s3 = st.selectbox("📌 Project Status", VALID_STATUSES, key="d3s")

            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("🔮 Prédire & Générer Alerte", use_container_width=True, type="primary", key="d3btn"):
                s3_enc = int(le3.transform([s3])[0])
                X3new  = np.array([[h3, b3, c3, s3_enc]])
                raw3   = float(model3.predict(X3new)[0])
                prog3  = float(np.clip(raw3, 0, 1))
                alert3, abg, atc = status_label(prog3, s3)

                col_r1, col_r2 = st.columns(2, gap="large")
                with col_r1:
                    cc = color_progress(prog3)
                    st.markdown(f"""
                    <div class="result-card">
                        <div style="font-size:3rem;font-weight:800;color:{cc};margin-bottom:6px;">{prog3:.1%}</div>
                        <div style="color:#64748B;font-size:.9rem;margin-bottom:12px;">Progression prédite</div>
                        {progress_html(prog3)}
                    </div>""", unsafe_allow_html=True)

                with col_r2:
                    st.markdown(f"""
                    <div class="result-card">
                        <div style="font-size:.75rem;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.6px;margin-bottom:.6rem;">Niveau d'Alerte</div>
                        <div style="font-size:2.2rem;margin-bottom:.8rem;">{alert3.split()[0]}</div>
                        <span class="status-badge" style="background:{abg};color:{atc};font-size:1rem;">{alert3}</span>
                        <div style="margin-top:1rem;" class="info-box">
                            <b>Statut :</b> {s3}<br>
                            <b>Progress prédit :</b> {prog3*100:.2f}%<br>
                            <b>Modèle :</b> XGBoost Regressor
                        </div>
                    </div>""", unsafe_allow_html=True)

    # ── Tab 2 ───────────────────────────────────────────────────
    with t2:
        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2, c3c = st.columns(3)
        c1.metric("MAE",  metrics3["MAE"])
        c2.metric("RMSE", metrics3["RMSE"])
        c3c.metric("R²",  metrics3["R²"])

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="info-box">
            <b>Modèle :</b> XGBoost Regressor<br>
            <b>Features :</b> Hours Spent, Budget, Actual Cost, Project Status (encodé)<br>
            <b>Cible :</b> Progress (0→1)<br>
            <b>Split :</b> 80% train / 20% test · random_state=42<br>
            <b>Alert Logic :</b>
            Completed / ≥1.0 → ✅ COMPLETED &nbsp;|&nbsp;
            ≥0.7 → 🔵 ON TRACK &nbsp;|&nbsp;
            ≥0.4 → 🟡 BEHIND &nbsp;|&nbsp;
            &lt;0.4 → 🔴 CRITICAL
        </div>""", unsafe_allow_html=True)

    # ── Tab 3 ───────────────────────────────────────────────────
    with t3:
        st.markdown("<br>", unsafe_allow_html=True)
        col_sc3, col_dist3 = st.columns(2, gap="large")

        with col_sc3:
            st.markdown("#### 🎯 Réel vs Prédit")
            y_te3, y_pr3 = preds3
            fig, ax = fig_light(6, 5)
            ax.scatter(y_te3, y_pr3, color=PRIMARY, alpha=.7, s=55, edgecolors="#0F3460", linewidths=.5, zorder=3)
            mn3 = min(y_te3.min(), y_pr3.min())-.05
            mx3 = max(y_te3.max(), y_pr3.max())+.05
            ax.plot([mn3,mx3],[mn3,mx3], color="#EF4444", linestyle="--", lw=2, label="Parfait")
            ax.set_xlabel("Réel"); ax.set_ylabel("Prédit")
            ax.set_title("Réel vs Prédit — XGBoost", fontweight="700")
            ax.legend(); ax.grid(color="#DDE3EE", linestyle="--", alpha=.4)
            ax.text(.05,.92,f"R²={metrics3['R²']:.4f}", transform=ax.transAxes,
                    color="#16A34A", fontsize=10, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=.3", facecolor="#F8FAFC", edgecolor="#DDE3EE"))
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        with col_dist3:
            st.markdown("#### 📊 Distribution Progress par Statut")
            fig, ax = fig_light(6, 5)
            palette = {"Behind":"#F38BA8","On Track":"#A6E3A1","Completed":"#93C5FD","On Hold":"#FAB387"}
            for status in VALID_STATUSES:
                sub = df3[df3["Project Status"]==status]["Progress"]
                if len(sub) > 1:
                    sub.plot(kind="kde", ax=ax, label=status, color=palette.get(status,"#CBD5E1"), linewidth=2)
            ax.set_xlabel("Progress"); ax.set_ylabel("Densité")
            ax.set_title("Distribution Progress par Statut", fontweight="700")
            ax.legend(); ax.grid(color="#DDE3EE", linestyle="--", alpha=.4)
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

# ══════════════════════════════════════════════════════════════════
else:  # DSO 4 — Marketplace Recommendation
# ══════════════════════════════════════════════════════════════════

    model4, items_df4, metrics4 = train_dso4()

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">DSO 4 · Recommendation</div>
        <div class="hero-title">Marketplace Recommandation Items</div>
        <div class="hero-sub">Content-Based Filtering · TF-IDF + Cosine Similarity · Intelligent Suggestions</div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-icon">🛍️</div><div class="kpi-val">{len(items_df4)}</div><div class="kpi-lbl">Items</div></div>
        <div class="kpi-card"><div class="kpi-icon">📦</div><div class="kpi-val" style="color:{PRIMARY}">{items_df4['category'].nunique()}</div><div class="kpi-lbl">Catégories</div></div>
        <div class="kpi-card"><div class="kpi-icon">⭐</div><div class="kpi-val" style="color:#F59E0B">{items_df4['rating'].mean():.2f}</div><div class="kpi-lbl">Note Moyenne</div></div>
        <div class="kpi-card"><div class="kpi-icon">🏪</div><div class="kpi-val" style="color:#22C55E">{items_df4['brand'].nunique()}</div><div class="kpi-lbl">Marques</div></div>
    </div>""", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🎯 Recommandations", "📊 Catalogue", "📈 Analyse"])

    with t1:
        st.markdown("<br>", unsafe_allow_html=True)
        _, center4, _ = st.columns([1, 5, 1])
        with center4:
            st.subheader("📌 Sélectionnez un article pour obtenir des recommandations")
            selected_item = st.selectbox(
                "Choisir un article :",
                items_df4['name'].values,
                key="d4item"
            )
            n_recs = st.slider("Nombre de recommandations", 1, 10, 5, key="d4n")

            if st.button("🎯 Générer Recommandations", use_container_width=True, type="primary", key="d4btn"):
                recs = get_recommendations_dso4(selected_item, model4, items_df4, n=n_recs)
                st.markdown("<br>", unsafe_allow_html=True)
                st.success(f"✅ {len(recs)} recommandations trouvées pour: **{selected_item}**")

                for idx, (_, item) in enumerate(recs.iterrows(), 1):
                    col1, col2 = st.columns([1, 4], gap="large")
                    with col1:
                        st.markdown(f"<div style='font-size:3rem;text-align:center;'>{get_emoji_by_category(item['category'])}</div>", unsafe_allow_html=True)
                    with col2:
                        st.markdown(f"""
                        **#{idx} — {item['name']}**  
                        🔗 **Similarité:** {item['similarity']:.2%}  |  
                        ⭐ **Note:** {item['rating']:.1f}/5 ({item['reviews']} avis)  
                        💰 **Prix:** ${item['price']:.2f}  |  
                        🏷️ **Marque:** {item['brand']}
                        """)
                        st.write(f"*{item['description'][:100]}...*")
                        st.markdown("---")

    with t2:
        st.markdown("<br>", unsafe_allow_html=True)
        col_cat, col_sort = st.columns(2)
        with col_cat:
            selected_cat = st.multiselect("Filtrer par catégorie:", items_df4['category'].unique(), key="d4cat")
        with col_sort:
            sort_by = st.selectbox("Trier par:", ["name", "price", "rating", "reviews"], key="d4sort")

        filtered = items_df4.copy()
        if selected_cat:
            filtered = filtered[filtered['category'].isin(selected_cat)]
        filtered = filtered.sort_values(sort_by, ascending=(sort_by != "rating"))

        st.dataframe(
            filtered[['name', 'category', 'brand', 'price', 'rating', 'reviews']].reset_index(drop=True),
            use_container_width=True,
            height=500
        )

    with t3:
        st.markdown("<br>", unsafe_allow_html=True)
        col_stats1, col_stats2 = st.columns(2, gap="large")

        with col_stats1:
            st.markdown("#### 📊 Distribution par Catégorie")
            cat_counts = items_df4['category'].value_counts()
            fig, ax = fig_light(6, 5)
            ax.barh(cat_counts.index, cat_counts.values, color=PRIMARY, alpha=0.8, edgecolor="white", linewidth=2)
            ax.set_xlabel("Nombre d'items")
            ax.set_title("Items par Catégorie", fontweight="700")
            for i, v in enumerate(cat_counts.values):
                ax.text(v + 0.1, i, str(v), va="center", fontweight="bold")
            ax.grid(axis='x', color="#DDE3EE", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_stats2:
            st.markdown("#### ⭐ Distribution des Ratings")
            fig, ax = fig_light(6, 5)
            ax.hist(items_df4['rating'], bins=15, color="#F59E0B", alpha=0.7, edgecolor="white", linewidth=2)
            ax.axvline(items_df4['rating'].mean(), color="#EF4444", linestyle="--", linewidth=2, label=f"Moyenne: {items_df4['rating'].mean():.2f}")
            ax.set_xlabel("Rating")
            ax.set_ylabel("Nombre d'items")
            ax.set_title("Distribution des Notes", fontweight="700")
            ax.legend()
            ax.grid(color="#DDE3EE", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("---")
        st.markdown(f"""
        <div class="info-box">
            <b>Algorithme:</b> Content-Based Filtering (TF-IDF + Cosine Similarity)<br>
            <b>Features:</b> Nom, Catégorie, Marque, Description<br>
            <b>Métrique:</b> Similarité Cosinus (0→1)<br>
            <b>Items Total:</b> {len(items_df4)}<br>
            <b>Précision:</b> Basée sur les propriétés intrinsèques du produit
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center;color:#94A3B8;font-size:.78rem;padding:1.5rem 0 .5rem;">
    ML Project Dashboard · DSO 1 · DSO 2 · DSO 3 · DSO 4 · Project2029.csv · Streamlit Light Mode
</div>""", unsafe_allow_html=True)
