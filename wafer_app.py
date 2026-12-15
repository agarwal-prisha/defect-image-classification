"""Run with: python -m streamlit run wafer_app.py"""
import csv
import io
from pathlib import Path

import numpy as np
import streamlit as st
from tensorflow import keras

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DEFECTS = ("Center cluster", "Interior ring", "Edge cluster", "Edge ring",
           "Local cluster", "Near-full failure", "Scratch pattern", "Scattered failures")
DESCRIPTIONS = (
    "Failed chips cluster around the center of the wafer.",
    "Failed chips form a ring inside the wafer perimeter.",
    "Failed chips cluster along one section of the outer edge.",
    "Failed chips trace the outer rim of the wafer.",
    "Failed chips are concentrated in a limited area.",
    "Failed chips cover most of the wafer.",
    "Failed chips trace a narrow line across part of the wafer.",
    "Failed chips are scattered across the wafer.",
)
COLORS = np.array([[246, 248, 250], [104, 122, 140], [191, 60, 30]], dtype=np.uint8)


METHODS = {
    "run2": "Run 2 · Combined patterns (original orientation)",
    "run3": "Run 3 · Combined patterns (trained across orientations)",
    "run4": "Run 4 · Individual defect scores",
}


def predict_flags(run, batch, patterns):
    scores = np.asarray(load_model(run)(batch, training=False))[0]
    return scores >= 0.5 if run == "run4" else patterns[np.argmax(scores)]


def describe(flags):
    return ", ".join(name for name, active in zip(DEFECTS, flags) if active) or "No labeled defect pattern"


@st.cache_data
def load_patterns():
    with np.load(DATA / "wafer_split_v1.npz", allow_pickle=False) as split:
        return split["class_patterns"].astype(bool)


@st.cache_data
def load_examples():
    with np.load(DATA / "wafer_split_v1.npz", allow_pickle=False) as split:
        indices = split["val_idx"].ravel()
    with np.load(DATA / "MixedWM38.npz", allow_pickle=False) as data:
        return indices, data["arr_0"][indices].astype(np.uint8), data["arr_1"][indices].astype(bool)


@st.cache_resource
def load_model(run):
    return keras.models.load_model(RESULTS / run / "best_model.keras", compile=False)


@st.cache_data(show_spinner="Screening sample wafers with both classifiers…")
def screen_samples():
    _, maps, _ = load_examples()
    batch = maps.reshape(-1, 52, 52, 1)
    combined = load_model("run3").predict(batch, batch_size=64, verbose=0)
    individual = load_model("run4").predict(batch, batch_size=64, verbose=0)
    return load_patterns()[np.argmax(combined, axis=1)], individual >= 0.5


def shortlist(ids):
    combined, individual = screen_samples()
    target = st.selectbox("Pattern to find", ["Any pattern"] + list(DEFECTS))
    keep = np.ones(len(ids), dtype=bool)
    if target != "Any pattern":
        bit = DEFECTS.index(target)
        keep = combined[:, bit] | individual[:, bit]
    disagreement = np.any(combined != individual, axis=1)
    if st.checkbox("Only show wafers where the two methods disagree"):
        keep &= disagreement
    positions = np.flatnonzero(keep).tolist()
    st.write(f"{len(positions):,} of {len(ids):,} sample wafers match your filters.")
    if positions:
        rows = [{"Wafer ID": int(ids[i]), "Combined-pattern prediction": describe(combined[i]),
                 "Individual-pattern prediction": describe(individual[i]),
                 "Methods disagree": "Yes" if disagreement[i] else "No"} for i in positions]
        st.dataframe(rows[:25], hide_index=True)
        if len(rows) > 25:
            st.caption("Showing the first 25 matches. The download contains every match.")
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        st.download_button("Download matching wafers", output.getvalue(), "wafer_shortlist.csv", "text/csv")
    return positions


def main():
    st.set_page_config(page_title="Wafer pattern review", layout="centered")
    st.title("Wafer pattern review")
    st.write("Inspect the arrangement of failed chips after electrical testing. "
             "Select a sample wafer to see which defect patterns it resembles.")

    try:
        ids, maps, labels = load_examples()
        patterns = load_patterns()
        mode = st.radio("Review mode", ["Inspect one wafer", "Screen sample batch"], horizontal=True)
        choices = range(len(ids))
        if mode == "Screen sample batch":
            st.caption("Screen the validation maps in their original orientation. A wafer matches if either classifier flags the selected pattern.")
            choices = shortlist(ids)
            if not choices:
                return
        pos = st.selectbox("Wafer to inspect", choices,
                           format_func=lambda i: f"Wafer {ids[i]}")
        wafer = maps[pos].reshape(52, 52)
        failed = np.count_nonzero(wafer == 2)
        tested = np.count_nonzero(wafer)
        left, right = st.columns([1, 1])
        with left:
            st.subheader("Electrical test map")
            angle = st.selectbox("Viewing angle", [0, 90, 180, 270],
                                 format_func=lambda a: "Original orientation" if a == 0 else f"{a}° counterclockwise")
            rotated = np.ascontiguousarray(np.rot90(wafer, angle // 90))
            pixels = COLORS[rotated].repeat(6, axis=0).repeat(6, axis=1)
            st.image(pixels, caption="Rust = failed · Slate = passed · White = outside wafer")
            st.caption(f"{failed:,} of {tested:,} tested chips failed"
                       + (f" ({failed / tested:.1%})." if tested else "."))
        batch = rotated[None, ..., None]
        with right:
            st.subheader("Suggested patterns")
            method = st.selectbox("Inspection method", list(METHODS), index=1,
                                  format_func=METHODS.get)
            primary = predict_flags(method, batch, patterns)
            if primary.any():
                for name, detail, selected in zip(DEFECTS, DESCRIPTIONS, primary):
                    if selected:
                        st.markdown(f"**{name}**")
                        st.write(detail)
            else:
                st.write("The classifier found no labeled defect pattern.")
            st.caption("These suggestions describe the shape of failures on the map. "
                       "Their physical cause requires further investigation.")

        with st.expander("Check against the sample’s recorded label"):
            st.write(describe(labels[pos]))
            st.caption("This reference label comes from the MixedWM38 validation set.")
    except (OSError, ValueError) as error:
        st.error(f"Could not open the wafer or its saved model: {error}")


if __name__ == "__main__":
    main()
