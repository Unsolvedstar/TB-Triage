"""
TB screening triage demo -- batch queue view.

Upload a batch of chest X-rays; the app scores every image and ranks them by
TB probability, highest first, so the queue itself reflects what this tool
is actually for: re-ordering a radiologist's review queue so the
highest-risk films get looked at first, not reading images one at a time.
Selecting any row shows that case's Grad-CAM overlay.

Run:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from src.infer import load_model_and_config, run_triage
from src.lung_crop import load_segmentation_model

st.set_page_config(page_title="TB Screening Triage", page_icon="🫁", layout="wide")

st.title("🫁 TB Screening Triage")
st.caption(
    "Flags chest X-rays with TB-suggestive findings for priority radiologist review. "
    "This is a triage aid, not a diagnostic device — every flagged and unflagged case "
    "still requires clinical review."
)


@st.cache_resource
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model_and_config(device)
    try:
        seg_model, seg_config = load_segmentation_model(device)
    except FileNotFoundError:
        seg_model, seg_config = None, None
    return model, config, device, seg_model, seg_config


model_path = Path("models/best_model.pt")
config_path = Path("models/config.json")
if not model_path.exists() or not config_path.exists():
    st.error(
        "No trained model found at models/best_model.pt. "
        "Run `python -m src.train` first."
    )
    st.stop()

model, config, device, seg_model, seg_config = get_model()

with st.sidebar:
    st.subheader("Model")
    st.metric("Test-set AUC", f"{config['test_auc']:.3f}")
    m1, m2 = st.columns(2)
    m1.metric("Sensitivity", f"{config['test_sensitivity_at_threshold']:.3f}")
    m2.metric("Specificity", f"{config['test_specificity_at_threshold']:.3f}")
    st.caption(
        f"Triage threshold {config['triage_threshold']:.3f}, tuned for "
        f"~{config['target_sensitivity'] * 100:.0f}% sensitivity on held-out validation data."
    )
    if seg_model is None:
        st.warning("No lung-segmentation model found — running without lung-crop preprocessing.")

uploaded_files = st.file_uploader(
    "Upload chest X-rays (PNG/JPG) — one or many",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.stop()

batch_key = tuple((f.name, f.size) for f in uploaded_files)

if st.session_state.get("_batch_key") != batch_key:
    upload_dir = Path("outputs") / "_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    progress = st.progress(0.0, text="Scoring...")
    for i, uploaded in enumerate(uploaded_files):
        tmp_path = upload_dir / uploaded.name
        with open(tmp_path, "wb") as f:
            f.write(uploaded.getbuffer())

        try:
            result, overlay = run_triage(
                str(tmp_path), model, config, device, seg_model=seg_model, seg_config=seg_config
            )
        except UnidentifiedImageError:
            st.warning(f"Skipped **{uploaded.name}** — not a readable image file.")
            continue

        rows.append({
            "filename": uploaded.name,
            "path": str(tmp_path),
            "tb_probability": result["tb_probability"],
            "flagged": result["flagged_for_priority_review"],
            "overlay": overlay,
        })
        progress.progress((i + 1) / len(uploaded_files), text=f"Scoring... {i + 1}/{len(uploaded_files)}")
    progress.empty()

    if not rows:
        st.error("No valid images were scored.")
        st.stop()

    st.session_state["_batch_key"] = batch_key
    st.session_state["_queue_df"] = (
        pd.DataFrame(rows).sort_values("tb_probability", ascending=False).reset_index(drop=True)
    )

queue_df = st.session_state["_queue_df"]
n_flagged = int(queue_df["flagged"].sum())

st.subheader(f"Priority queue — {n_flagged} of {len(queue_df)} flagged for priority review")

display_df = queue_df[["filename", "tb_probability", "flagged"]].copy()
display_df["tb_probability"] = display_df["tb_probability"] * 100
display_df.insert(0, "rank", range(1, len(display_df) + 1))

selection = st.dataframe(
    display_df,
    column_config={
        "rank": st.column_config.NumberColumn("#", width="small"),
        "filename": st.column_config.TextColumn("File"),
        "tb_probability": st.column_config.ProgressColumn(
            "TB probability", format="%.1f%%", min_value=0.0, max_value=100.0
        ),
        "flagged": st.column_config.CheckboxColumn("Flagged"),
    },
    hide_index=True,
    use_container_width=True,
    on_select="rerun",
    selection_mode="single-row",
)

selected_rows = selection.selection.rows if selection and selection.selection else []
selected_idx = selected_rows[0] if selected_rows else 0

st.divider()
case = queue_df.iloc[selected_idx]
st.markdown(f"### Case detail: `{case['filename']}`")

col1, col2 = st.columns(2)
with col1:
    st.image(Image.open(case["path"]), caption="Original", use_container_width=True)
with col2:
    st.image(case["overlay"], caption="Grad-CAM (model attention)", use_container_width=True)

prob_pct = case["tb_probability"] * 100
if case["flagged"]:
    st.error(f"⚠️ FLAGGED FOR PRIORITY REVIEW — TB probability: {prob_pct:.1f}%")
else:
    st.success(f"Not flagged — TB probability: {prob_pct:.1f}%")
