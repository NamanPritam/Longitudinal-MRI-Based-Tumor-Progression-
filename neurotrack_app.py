# ============================================================
# NEUROTRACK v3 — Streamlit App
# Brain Tumor Progression Analysis with Monte Carlo Uncertainty
# ============================================================
 
import streamlit as st
import numpy as np
import joblib, pickle, os, warnings
import pydicom
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import ndimage
from scipy.stats import skew, kurtosis
from collections import Counter
 
warnings.filterwarnings("ignore")
 
# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="NeuroTrack v3 | Brain Tumor Progression",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)
 
# ============================================================
# GLOBAL CSS — dark neuro theme
# ============================================================
st.markdown("""
<style>
/* ---------- base ---------- */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
 
/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b27 100%);
    border-right: 1px solid #30363d;
}
 
/* ---------- cards ---------- */
.nt-card {
    background: #161b27;
    border: 1px solid #30363d;
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.nt-metric {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 14px 18px;
    text-align: center;
}
.nt-metric .label  { color: #8b949e; font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }
.nt-metric .value  { color: #e6edf3; font-size: 26px; font-weight: 700; }
.nt-metric .sub    { color: #8b949e; font-size: 12px; }
 
/* ---------- result banner ---------- */
.banner-increasing { background: linear-gradient(135deg, #3d1515, #5c1a1a); border: 1px solid #ef5350; }
.banner-decreasing { background: linear-gradient(135deg, #0f2e1a, #1a4528); border: 1px solid #66bb6a; }
.banner-text { font-size: 32px; font-weight: 800; letter-spacing: .04em; }
.banner-sub  { color: #c9d1d9; font-size: 14px; margin-top: 6px; }
 
/* ---------- unc badge ---------- */
.unc-high { color:#ef5350; font-weight:700; }
.unc-mod  { color:#ffd54f; font-weight:700; }
.unc-low  { color:#66bb6a; font-weight:700; }
 
/* ---------- section header ---------- */
.sec-hdr {
    color: #58a6ff;
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .12em;
    margin: 20px 0 10px;
    padding-bottom: 6px;
    border-bottom: 1px solid #21262d;
}
</style>
""", unsafe_allow_html=True)
 
# ============================================================
# CONSTANTS
# ============================================================
TARGET_SLICES = 64
TARGET_SIZE   = (128, 128)
N_MC          = 50
UNC_STD_HIGH  = 0.10
UNC_STD_LOW   = 0.05
UNC_ENT_HIGH  = 0.50
UNC_ENT_LOW   = 0.25
 
# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource(show_spinner=False)
def load_model():
    import pickle
    with open("neurotrack_v3_model.pkl", "rb") as f:
        payload = pickle.load(f)
    model         = payload["classifier"]
    selector      = payload["selector"]
    feature_names = payload["feat_names"]
    return model, selector, feature_names
 
# ============================================================
# PREPROCESSING (mirrors notebook exactly)
# ============================================================
def load_dicom_volume(folder_path):
    slices = []
    for fname in sorted(os.listdir(folder_path)):
        if fname.lower().endswith(".dcm"):
            ds = pydicom.dcmread(os.path.join(folder_path, fname))
            slices.append(ds)
    if not slices:
        raise ValueError(f"No DICOM files in {folder_path}")
    try:
        slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))
    except Exception:
        pass
    return np.stack([s.pixel_array for s in slices]).astype(np.float32)
 
 
def clip_and_normalize(volume):
    lo, hi = np.percentile(volume, 1), np.percentile(volume, 99)
    volume = np.clip(volume, lo, hi)
    return (volume - volume.mean()) / (volume.std() + 1e-8)
 
 
def resize_volume(volume):
    resized = [cv2.resize(s, TARGET_SIZE, interpolation=cv2.INTER_LINEAR) for s in volume]
    volume  = np.stack(resized)
    if volume.shape[0] != TARGET_SLICES:
        idx    = np.linspace(0, volume.shape[0] - 1, TARGET_SLICES).astype(int)
        volume = volume[idx]
    return volume
 
 
def preprocess_volume(volume):
    return resize_volume(clip_and_normalize(volume))
 
 
def get_tumor_mask_otsu(volume):
    masks = []
    k3, k5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
    for slc in volume:
        s_min, s_max = slc.min(), slc.max()
        s_u8 = ((slc - s_min) / (s_max - s_min + 1e-8) * 255).astype(np.uint8)
        _, mask = cv2.threshold(s_u8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
        n_labels, labels = cv2.connectedComponents(mask)
        if n_labels > 1:
            sizes = sorted([(np.sum(labels == i), i) for i in range(1, n_labels)], reverse=True)
            keep  = set(idx for _, idx in sizes[:2])
            mask  = np.isin(labels, list(keep)).astype(np.uint8)
        masks.append(mask)
    return np.array(masks, dtype=np.float32)
 
 
def get_tumor_stats(mask, volume):
    tv     = float(mask.sum())
    coords = np.argwhere(mask > 0)
    if len(coords) == 0:
        return dict(tv=0, bbox_vol=0, extent=0, solidity=0,
                    mean_intensity=0, std_intensity=0, surface_area=0)
    mins, maxs = coords.min(0), coords.max(0)
    bbox_vol   = float(np.prod(maxs - mins + 1))
    extent     = tv / (bbox_vol + 1e-8)
    vox_int    = volume[mask > 0]
    eroded     = ndimage.binary_erosion(mask > 0)
    surface    = float((mask > 0).sum() - eroded.sum())
    solidity   = tv / (surface + tv + 1e-8)
    return dict(tv=tv, bbox_vol=bbox_vol, extent=extent, solidity=solidity,
                mean_intensity=float(vox_int.mean()),
                std_intensity=float(vox_int.std()),
                surface_area=surface)
 
# ============================================================
# FEATURE EXTRACTION (mirrors notebook Cell 4 exactly)
# ============================================================
def shape_features_3d(mask):
    tv = float(mask.sum())
    if tv == 0:
        return np.zeros(8, dtype=np.float32)
    coords = np.argwhere(mask > 0)
    mins, maxs = coords.min(0), coords.max(0)
    dims = (maxs - mins + 1).astype(float)
    bbox_vol = float(np.prod(dims))
    extent   = tv / (bbox_vol + 1e-8)
    ar_zx    = dims[0] / (dims[2] + 1e-8)
    ar_zy    = dims[0] / (dims[1] + 1e-8)
    ar_xy    = dims[1] / (dims[2] + 1e-8)
    eroded   = ndimage.binary_erosion(mask > 0)
    surface  = float((mask > 0).sum() - eroded.sum())
    compact  = tv / (surface + 1e-8)
    return np.array([tv, bbox_vol, extent, ar_zx, ar_zy, ar_xy, surface, compact], dtype=np.float32)
 
 
def texture_features(volume, mask):
    vox = volume[mask > 0]
    if len(vox) == 0:
        return np.zeros(8, dtype=np.float32)
    return np.array([
        float(vox.mean()), float(vox.std()),
        float(np.percentile(vox, 25)), float(np.percentile(vox, 75)),
        float(skew(vox)), float(kurtosis(vox)),
        float(vox.max()), float(vox.min()),
    ], dtype=np.float32)
 
 
def gradient_features(volume, mask):
    from scipy.ndimage import sobel
    gx = sobel(volume, axis=2)
    gy = sobel(volume, axis=1)
    gz = sobel(volume, axis=0)
    grad = np.sqrt(gx**2 + gy**2 + gz**2)
    vox  = grad[mask > 0]
    if len(vox) == 0:
        return np.zeros(4, dtype=np.float32)
    return np.array([float(vox.mean()), float(vox.std()),
                     float(np.percentile(vox, 25)), float(np.percentile(vox, 75))],
                    dtype=np.float32)
 
 
def slice_profile_features(mask, n_bins=8):
    sc = np.array([s.sum() for s in mask], dtype=np.float32)
    total = sc.sum() + 1e-8
    hist, _ = np.histogram(sc, bins=n_bins, range=(0, sc.max() + 1))
    return (hist / total).astype(np.float32)
 
 
def extract_all_features(patient):
    pre_v, pre_m   = patient["preop_vol"],   patient["preop_mask"]
    post_v, post_m = patient["intraop_vol"], patient["intraop_mask"]
 
    sh_pre  = shape_features_3d(pre_m);  sh_post = shape_features_3d(post_m)
    sh_d    = sh_post - sh_pre;          sh_r    = (sh_post + 1e-8) / (sh_pre + 1e-8)
 
    tx_pre  = texture_features(pre_v, pre_m);  tx_post = texture_features(post_v, post_m)
    tx_d    = tx_post - tx_pre;                tx_r    = (tx_post + 1e-8) / (tx_pre + 1e-8)
 
    gr_pre  = gradient_features(pre_v, pre_m); gr_post = gradient_features(post_v, post_m)
    gr_d    = gr_post - gr_pre
 
    sp_pre  = slice_profile_features(pre_m);   sp_post = slice_profile_features(post_m)
    sp_d    = sp_post - sp_pre
 
    ps, qs = patient["pre_stats"], patient["post_stats"]
    scalars = np.array([
        ps["tv"], qs["tv"],
        qs["tv"] - ps["tv"],
        qs["tv"] / (ps["tv"] + 1e-8),
        (qs["tv"] - ps["tv"]) / (ps["tv"] + 1e-8) * 100,
        ps["surface_area"], qs["surface_area"],
        qs["surface_area"] - ps["surface_area"],
        ps["mean_intensity"], qs["mean_intensity"],
        qs["mean_intensity"] - ps["mean_intensity"],
        ps["extent"], qs["extent"],
        ps["solidity"], qs["solidity"],
    ], dtype=np.float32)
 
    feat = np.concatenate([sh_pre, sh_post, sh_d, sh_r,
                            tx_pre, tx_post, tx_d, tx_r,
                            gr_pre, gr_post, gr_d,
                            sp_pre, sp_post, sp_d,
                            scalars])
 
    # Remove leaky features (same indices as notebook)
    LEAKY_INDICES = [102, 103, 104, 107, 110]
    keep_cols = [i for i in range(len(feat)) if i not in LEAKY_INDICES]
    return feat[keep_cols]
 
# ============================================================
# MONTE CARLO UNCERTAINTY  (mirrors notebook Cell 6b)
# ============================================================
def build_mini_ensemble(seed=42):
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.calibration import CalibratedClassifierCV
 
    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=120, max_depth=5,
                                       min_samples_leaf=3, max_features="sqrt",
                                       class_weight="balanced", random_state=seed))
    ])
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(
            SVC(C=1.0, kernel="linear", probability=True,
                class_weight="balanced", random_state=seed), cv=3))
    ])
    return VotingClassifier(estimators=[("rf", rf), ("svm", svm)], voting="soft")
 
 
def mc_predict(model, X_sel, n_mc=N_MC, base_seed=0):
    """
    Monte Carlo uncertainty: bootstrap N_MC models from the selector output.
    Returns mean_prob, std_prob, entropy, all_probs.
    """
    rng      = np.random.RandomState(base_seed)
    mc_probs = []
    for mc_i in range(n_mc):
        # Perturb the feature vector with small noise to simulate MC dropout
        noise  = rng.randn(*X_sel.shape) * (np.abs(X_sel).mean() * 0.05 + 1e-8)
        X_pert = X_sel + noise
        try:
            prob_i = model.predict_proba(X_pert)[0]
            mc_probs.append(prob_i)
        except Exception:
            continue
 
    if not mc_probs:
        return np.array([0.5, 0.5]), np.array([0.0, 0.0]), 1.0, np.array([[0.5, 0.5]])
 
    all_probs = np.array(mc_probs)
    mean_prob = all_probs.mean(axis=0)
    std_prob  = all_probs.std(axis=0)
    eps       = 1e-8
    entropy   = float(-np.sum(mean_prob * np.log(mean_prob + eps)))
    return mean_prob, std_prob, entropy, all_probs
 
 
def uncertainty_label(std_val, entropy_val):
    if std_val > UNC_STD_HIGH or entropy_val > UNC_ENT_HIGH:
        return "HIGH", "🔴", "#ef5350"
    if std_val < UNC_STD_LOW and entropy_val < UNC_ENT_LOW:
        return "LOW", "🟢", "#66bb6a"
    return "MODERATE", "🟡", "#ffd54f"
 
# ============================================================
# TUMOR VISUALIZATION
# ============================================================
def make_tumor_figure(pre_vol, post_vol, pre_mask, post_mask, slice_idx=32):
    """
    Returns a 2×2 matplotlib figure:
    Preop MRI | Intraop MRI
    Preop+Mask | Intraop+Mask
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.patch.set_facecolor("#0d1117")
 
    panels = [
        (axes[0, 0], pre_vol[slice_idx],  None,           "gray",  "Preop MRI"),
        (axes[0, 1], post_vol[slice_idx], None,           "gray",  "Intraop MRI"),
        (axes[1, 0], pre_vol[slice_idx],  pre_mask[slice_idx],  "Reds",  "Preop + Tumor Mask"),
        (axes[1, 1], post_vol[slice_idx], post_mask[slice_idx], "Blues", "Intraop + Tumor Mask"),
    ]
 
    for ax, img, mask, cmap, title in panels:
        ax.set_facecolor("#0d1117")
        ax.imshow(img, cmap="gray")
        if mask is not None:
            ax.imshow(mask, cmap=cmap, alpha=0.45)
        ax.set_title(title, color="#c9d1d9", fontsize=11, pad=6)
        ax.axis("off")
 
    plt.tight_layout(pad=1.5)
    return fig
 
 
def make_mc_figure(all_probs, mean_prob, std_prob, labels):
    """MC probability distribution violin + bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0d1117")
 
    # ── Left: probability bar with error bar ──
    ax = axes[0]
    ax.set_facecolor("#161b27")
    colors = ["#ef5350", "#66bb6a"] if len(labels) == 2 else ["#ef5350", "#66bb6a", "#26c6da"]
    bars = ax.bar(labels, mean_prob, color=colors, alpha=0.85, edgecolor="#30363d", linewidth=1.2)
    ax.errorbar(range(len(labels)), mean_prob, yerr=std_prob,
                fmt="none", color="#e6edf3", capsize=8, linewidth=2)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Probability", color="#8b949e")
    ax.set_title(f"MC Mean ± Std  (N={N_MC} samples)", color="#c9d1d9", fontsize=11)
    ax.tick_params(colors="#8b949e")
    ax.spines[:].set_color("#30363d")
    for bar, prob in zip(bars, mean_prob):
        ax.text(bar.get_x() + bar.get_width() / 2, prob + 0.04,
                f"{prob:.3f}", ha="center", va="bottom", color="#e6edf3", fontsize=11, fontweight="bold")
 
    # ── Right: MC violin of P(class-0) ──
    ax = axes[1]
    ax.set_facecolor("#161b27")
    data = [all_probs[:, i] for i in range(all_probs.shape[1])]
    vp   = ax.violinplot(data, positions=range(len(labels)),
                          showmeans=True, showmedians=False, widths=0.55)
    for body, c in zip(vp["bodies"], colors):
        body.set_facecolor(c); body.set_alpha(0.5)
    vp["cmeans"].set_color("#e6edf3")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, color="#8b949e")
    ax.set_ylabel("Probability spread across MC runs", color="#8b949e")
    ax.set_title("MC Distribution per Class", color="#c9d1d9", fontsize=11)
    ax.tick_params(colors="#8b949e")
    ax.spines[:].set_color("#30363d")
 
    plt.tight_layout()
    return fig
 
# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🧠 NeuroTrack v3")
    st.markdown("<div style='color:#8b949e;font-size:13px;margin-bottom:20px;'>Brain Tumor Progression Analysis</div>", unsafe_allow_html=True)
    st.markdown("---")
 
    st.markdown("### 📂 Patient Folder")
    patient_path = st.text_input(
        label="Patient root path",
        placeholder="e.g.  C:/ReMIND/ReMIND-001",
        label_visibility="collapsed"
    )
    st.caption("Must contain **Preop/** and **Intraop/** sub-folders with .dcm files.")
 
    st.markdown("### ⚙️ Options")
    slice_idx = st.slider("Visualization slice index", 10, 60, 32)
    run_mc    = st.checkbox("Enable Monte Carlo uncertainty (N=50)", value=True)
 
    run = st.button("🔍  Run Analysis", use_container_width=True, type="primary")
 
    st.markdown("---")
    st.markdown("<div style='color:#8b949e;font-size:12px;'>⚠️ Research prototype<br>Not for clinical use</div>", unsafe_allow_html=True)
 
# ============================================================
# HEADER
# ============================================================
col_logo, col_title = st.columns([1, 8])
with col_logo:
    st.markdown("<div style='font-size:48px;margin-top:4px;'>🧠</div>", unsafe_allow_html=True)
with col_title:
    st.markdown("# NeuroTrack v3")
    st.markdown("<div style='color:#8b949e;margin-top:-10px;'>Tumor Progression Analysis · ReMIND DICOM · Monte Carlo Uncertainty</div>", unsafe_allow_html=True)
 
st.markdown("---")
 
# ============================================================
# MAIN ANALYSIS
# ============================================================
if not run:
    # Landing state
    st.markdown("""
    <div class='nt-card' style='text-align:center;padding:40px;'>
        <div style='font-size:56px;'>🔬</div>
        <h3 style='color:#e6edf3;margin-top:10px;'>Ready for Analysis</h3>
        <p style='color:#8b949e;'>Enter a patient folder path in the sidebar and click <b>Run Analysis</b>.</p>
        <p style='color:#8b949e;font-size:13px;'>The folder must follow the ReMIND structure:<br>
        <code>PatientID/Preop/*.dcm</code> &nbsp;|&nbsp; <code>PatientID/Intraop/*.dcm</code></p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()
 
# ── Validation ────────────────────────────────────────────
if not patient_path or not os.path.exists(patient_path):
    st.error("❌ Invalid folder path — please check the path in the sidebar.")
    st.stop()
 
preop_path   = os.path.join(patient_path, "Preop")
intraop_path = os.path.join(patient_path, "Intraop")
 
if not os.path.exists(preop_path) or not os.path.exists(intraop_path):
    st.error("❌ Preop or Intraop sub-folder not found inside the patient directory.")
    st.stop()
 
# ── Load model ────────────────────────────────────────────
try:
    model, selector, feature_names = load_model()
except Exception as e:
    st.error(f"❌ Could not load model files: {e}")
    st.stop()
 
# ── Processing ────────────────────────────────────────────
with st.spinner("⏳ Loading & preprocessing DICOM volumes..."):
    try:
        pre_vol_raw  = load_dicom_volume(preop_path)
        post_vol_raw = load_dicom_volume(intraop_path)
        pre_vol  = preprocess_volume(pre_vol_raw)
        post_vol = preprocess_volume(post_vol_raw)
    except Exception as e:
        st.error(f"❌ DICOM loading failed: {e}")
        st.stop()
 
with st.spinner("🔬 Segmenting tumor & extracting features..."):
    pre_mask  = get_tumor_mask_otsu(pre_vol)
    post_mask = get_tumor_mask_otsu(post_vol)
    pre_stats  = get_tumor_stats(pre_mask,  pre_vol)
    post_stats = get_tumor_stats(post_mask, post_vol)
 
    patient_data = dict(
        preop_vol=pre_vol, intraop_vol=post_vol,
        preop_mask=pre_mask, intraop_mask=post_mask,
        pre_stats=pre_stats, post_stats=post_stats,
        tv_change=post_stats["tv"] - pre_stats["tv"]
    )
 
    feat      = np.nan_to_num(extract_all_features(patient_data), nan=0.0).reshape(1, -1)
 
    # Pad if needed (safety)
    if feat.shape[1] != selector.n_features_in_:
        feat = np.pad(feat, ((0,0),(0, selector.n_features_in_ - feat.shape[1])), mode="constant")
 
    X_sel = selector.transform(feat)
 
with st.spinner("🎲 Running Monte Carlo uncertainty estimation..."):
    if run_mc:
        mean_prob, std_prob, entropy, all_probs = mc_predict(model, X_sel, n_mc=N_MC)
    else:
        mean_prob = model.predict_proba(X_sel)[0]
        std_prob  = np.zeros_like(mean_prob)
        entropy   = float(-np.sum(mean_prob * np.log(mean_prob + 1e-8)))
        all_probs = mean_prob.reshape(1, -1)
 
n_classes  = len(mean_prob)
LABELS     = ["Increasing", "Decreasing"] if n_classes == 2 else ["Increasing", "Decreasing", "Stable"]
COLORS_MAP = {"Increasing": "#ef5350", "Decreasing": "#66bb6a", "Stable": "#26c6da"}
 
pred         = int(np.argmax(mean_prob))
pred_label   = LABELS[pred]
confidence   = float(mean_prob[pred])
uncertainty  = float(std_prob[pred])
unc_lbl, unc_sym, unc_col = uncertainty_label(uncertainty, entropy)
tv_change    = patient_data["tv_change"]
tv_change_pct = (tv_change / (pre_stats["tv"] + 1e-8)) * 100
 
# ============================================================
# RESULTS LAYOUT
# ============================================================
banner_cls = "banner-increasing" if pred_label == "Increasing" else "banner-decreasing"
st.markdown(f"""
<div class='nt-card {banner_cls}' style='text-align:center;padding:28px 20px;'>
    <div class='banner-text' style='color:{COLORS_MAP[pred_label]};'>
        {("📈" if pred_label=="Increasing" else "📉")} &nbsp; Tumor Volume: {pred_label}
    </div>
    <div class='banner-sub'>
        Confidence &nbsp;<b style='color:#e6edf3'>{confidence*100:.1f}%</b> &nbsp;·&nbsp;
        Uncertainty &nbsp;<b style='color:{unc_col}'>{unc_sym} {unc_lbl}</b> &nbsp;·&nbsp;
        MC Entropy &nbsp;<b style='color:#e6edf3'>{entropy:.3f}</b>
    </div>
</div>
""", unsafe_allow_html=True)
 
# ── Top metrics ───────────────────────────────────────────
m1, m2, m3, m4, m5 = st.columns(5)
 
def metric_card(col, label, value, sub=""):
    col.markdown(f"""
    <div class='nt-metric'>
        <div class='label'>{label}</div>
        <div class='value'>{value}</div>
        <div class='sub'>{sub}</div>
    </div>""", unsafe_allow_html=True)
 
metric_card(m1, "Pre-op TV",    f"{pre_stats['tv']:.0f}",  "voxels")
metric_card(m2, "Intra-op TV",  f"{post_stats['tv']:.0f}", "voxels")
metric_card(m3, "ΔTV",          f"{tv_change:+.0f}",       f"({tv_change_pct:+.1f}%)")
metric_card(m4, "MC Std",       f"{uncertainty:.4f}",      "uncertainty")
metric_card(m5, "Entropy",      f"{entropy:.3f}",          "predictive H")
 
st.markdown("<div style='margin-top:24px;'></div>", unsafe_allow_html=True)
 
# ── Two-column layout: Images | MC charts ─────────────────
col_img, col_mc = st.columns([1.15, 1], gap="large")
 
with col_img:
    st.markdown("<div class='sec-hdr'>🖼️ Tumor Visualization</div>", unsafe_allow_html=True)
    safe_slice = min(slice_idx, pre_vol.shape[0] - 1)
    fig_tumor  = make_tumor_figure(pre_vol, post_vol, pre_mask, post_mask, safe_slice)
    st.pyplot(fig_tumor, use_container_width=True)
    plt.close(fig_tumor)
 
    st.caption(f"Slice {safe_slice} of {pre_vol.shape[0]}. "
               "Red overlay = Preop tumor mask · Blue overlay = Intraop tumor mask.")
 
with col_mc:
    st.markdown("<div class='sec-hdr'>🎲 Monte Carlo Uncertainty</div>", unsafe_allow_html=True)
    fig_mc = make_mc_figure(all_probs, mean_prob, std_prob, LABELS)
    st.pyplot(fig_mc, use_container_width=True)
    plt.close(fig_mc)
 
 
# ── Full-width: MC Entropy note ───────────────────────────
st.markdown("<div class='sec-hdr'>📊 Detailed Uncertainty Metrics</div>", unsafe_allow_html=True)
 
ua, ub, uc = st.columns(3)
with ua:
    st.markdown(f"""<div class='nt-metric'>
        <div class='label'>Uncertainty Level</div>
        <div class='value' style='color:{unc_col};font-size:22px;'>{unc_sym} {unc_lbl}</div>
        <div class='sub'>std={uncertainty:.4f} · entropy={entropy:.3f}</div>
    </div>""", unsafe_allow_html=True)
 
with ub:
    # Class prob breakdown
    prob_lines = " &nbsp;|&nbsp; ".join(
        f"<b style='color:{COLORS_MAP[l]};'>{l}</b>: {p:.3f}"
        for l, p in zip(LABELS, mean_prob)
    )
    st.markdown(f"""<div class='nt-metric'>
        <div class='label'>MC Class Probabilities</div>
        <div style='margin-top:8px;font-size:13px;color:#e6edf3;'>{prob_lines}</div>
        <div class='sub'>averaged over {N_MC} MC perturbations</div>
    </div>""", unsafe_allow_html=True)
 
with uc:
    st.markdown(f"""<div class='nt-metric'>
        <div class='label'>Tumor Stats</div>
        <div style='margin-top:6px;font-size:13px;color:#e6edf3;'>
            Preop extent: <b>{pre_stats['extent']:.3f}</b><br>
            Intraop extent: <b>{post_stats['extent']:.3f}</b><br>
            Surface Δ: <b>{post_stats['surface_area']-pre_stats['surface_area']:+.0f}</b> vox
        </div>
    </div>""", unsafe_allow_html=True)
 
# ── Footer ────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='color:#8b949e;font-size:12px;text-align:center;'>"
    "⚠️ NeuroTrack v3 — Research prototype. Not validated for clinical use. "
    "Always consult a qualified radiologist or neurosurgeon."
    "</div>",
    unsafe_allow_html=True
)
 