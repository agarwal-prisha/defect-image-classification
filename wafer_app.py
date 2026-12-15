"""Run with: python -m streamlit run wafer_app.py"""
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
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
    demo_path = DATA / "demo_wafers.npz"
    if demo_path.is_file():
        with np.load(demo_path, allow_pickle=False) as demo:
            return demo["ids"], demo["maps"], demo["labels"]
    with np.load(DATA / "wafer_split_v1.npz", allow_pickle=False) as split:
        indices = split["val_idx"].ravel()
    with np.load(DATA / "MixedWM38.npz", allow_pickle=False) as data:
        return indices, data["arr_0"][indices].astype(np.uint8), data["arr_1"][indices].astype(bool)


@st.cache_resource
def load_model(run):
    return keras.models.load_model(RESULTS / run / "best_model.keras", compile=False)


def batch_flags(method, maps):
    scores = load_model(method).predict(maps.reshape(-1, 52, 52, 1), batch_size=64, verbose=0)
    return scores >= 0.5 if method == "run4" else load_patterns()[scores.argmax(axis=1)]


@st.cache_data(show_spinner="Screening sample wafers…")
def sample_flags(method):
    _, maps, _ = load_examples()
    return batch_flags(method, maps)


def wafer_detail(name, wafer, prediction, label=None):
    st.subheader(str(name))
    st.image(COLORS[wafer].repeat(10, axis=0).repeat(10, axis=1), width=520,
             caption="Rust = failed · Slate = passed · White = outside wafer")
    tested = int(np.count_nonzero(wafer))
    failed = int(np.count_nonzero(wafer == 2))
    rate = f" · {failed / tested:.1%}" if tested else ""
    st.markdown(f"**Electrical test result**  \n{failed:,} of {tested:,} tested chips failed{rate}")
    if label is not None:
        with st.expander("Recorded sample label"):
            st.write(describe(label))


def review_batch(ids, maps, flags, method, labels=None):
    maps = np.asarray(maps).reshape(-1, 52, 52)
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        query = st.text_input("Search wafers", placeholder="Wafer ID or suggested pattern").strip().casefold()
        keep = np.ones(len(ids), dtype=bool)
        if labels is not None:
            with st.expander("Screening filters"):
                target = st.selectbox("Pattern flagged by either screening model", ["All patterns", *DEFECTS])
                disagree = st.checkbox("Only show disagreements")
            if target != "All patterns" or disagree:
                a, b = sample_flags("run3"), sample_flags("run4")
                if target != "All patterns":
                    keep &= (a | b)[:, DEFECTS.index(target)]
                if disagree:
                    keep &= np.any(a != b, axis=1)
        positions = []
        rows = []
        for i in np.flatnonzero(keep):
            name = str(ids[i])
            patterns = describe(flags[i])
            if query and query not in (name + " " + patterns).casefold():
                continue
            wafer = maps[i]
            tested = int(np.count_nonzero(wafer))
            failed = int(np.count_nonzero(wafer == 2))
            positions.append(i)
            rows.append({"Wafer ID": name, "Suggested patterns": patterns,
                         "Failed chips (%)": round(100 * failed / tested, 2) if tested else None,
                         "Failed chips": failed, "Tested chips": tested, "Method": METHODS[method]})
        if not rows:
            st.info("No wafers match your search and filters.")
            return
        st.caption(f"{len(rows):,} matching wafers · Select a row to inspect its map.")
        key = hashlib.sha256(repr(([r["Wafer ID"] for r in rows], method)).encode()).hexdigest()
        selection = st.dataframe(rows, hide_index=True, use_container_width=True, height=460,
                                 column_order=["Wafer ID", "Suggested patterns", "Failed chips (%)"],
                                 key="table_" + key, on_select="rerun", selection_mode="single-row")
        selected = selection.selection.rows
        pos = positions[selected[0]] if selected else positions[0]
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        st.download_button("Download matching wafers", output.getvalue(), "wafer_shortlist.csv", "text/csv")
    with right:
        wafer_detail(ids[pos], maps[pos], flags[pos], None if labels is None else labels[pos])


def read_uploaded_map(file, palette):
    file.seek(0)
    if Path(file.name).suffix.lower() == ".csv":
        grid = np.loadtxt(file, delimiter=",", ndmin=2)
        if grid.shape != (52, 52) or not np.isin(grid, [0, 1, 2]).all():
            raise ValueError("Use 52 rows and 52 columns containing only 0, 1 and 2.")
        return grid.astype(np.uint8)

    with Image.open(file) as image:
        if image.format != "PNG" or image.size != (52, 52):
            raise ValueError("Use a 52 × 52 PNG with one pixel per grid cell.")
        if image.mode == "L":
            gray = np.asarray(image)
            if np.isin(gray, [0, 1, 2]).all() and "transparency" not in image.info:
                return gray.copy()
        rgba = np.asarray(image.convert("RGBA"))
    if np.any(rgba[..., 3] != 255):
        raise ValueError("Use an opaque color for the area outside the wafer.")
    matches = (rgba[..., None, :3] == palette).all(axis=-1)
    if not matches.any(axis=-1).all():
        raise ValueError("Some pixels differ from the three selected colors. Check the palette or export the numeric CSV.")
    return matches.argmax(axis=-1).astype(np.uint8)


def inspect_uploads(method):
    st.write("Upload one electrical test map per wafer. The filename identifies the wafer in your results.")
    st.caption("PNG: 52 × 52 pixels, one pixel per grid cell. CSV: a 52 × 52 grid without headers, with 0 = outside, 1 = pass, 2 = fail.")
    files = st.file_uploader("Wafer maps", type=["png", "csv"], accept_multiple_files=True)
    if not files:
        return
    names = [file.name for file in files]
    if len(set(names)) != len(names):
        st.error("Give each wafer file a unique filename.")
        return
    palette = COLORS
    if any(name.lower().endswith(".png") for name in names):
        with st.expander("Set colors used in your PNG maps"):
            st.caption("Use the same palette for every color PNG in this batch. Grayscale PNGs encoded with values 0, 1 and 2 are read directly.")
            colors = [st.color_picker(label, "#" + bytes(rgb).hex())
                      for label, rgb in zip(("Outside wafer", "Passing chip", "Failing chip"), COLORS)]
            if len(set(colors)) < 3:
                st.error("Choose three distinct colors.")
                return
            palette = np.array([list(bytes.fromhex(color[1:])) for color in colors])
    maps = []
    errors = []
    for file in files:
        try:
            wafer = read_uploaded_map(file, palette)
            if not wafer.any():
                raise ValueError("The map contains no tested chips.")
            maps.append(wafer)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            errors.append(f"{file.name} — {error}")
    if errors:
        for message in errors:
            st.error(message)
        return

    maps = np.stack(maps)
    digest = hashlib.sha256(maps.tobytes()).hexdigest()
    signature = (tuple(names), method, digest)
    result = st.session_state.get("upload_result")
    if result is None or result[0] != signature:
        pos = st.selectbox("Preview wafer", range(len(names)), format_func=names.__getitem__)
        st.image(COLORS[maps[pos]].repeat(10, axis=0).repeat(10, axis=1), width=520,
                 caption="Rust = failed · Slate = passed · White = outside wafer")
        if st.button(f"Analyze uploaded wafers ({len(files)})"):
            st.session_state.upload_result = (signature, batch_flags(method, maps))
            st.rerun()
        return
    review_batch(names, maps, result[1], method)


def main():
    st.set_page_config(page_title="Wafer pattern review", layout="wide")
    st.title("Wafer pattern review")
    mode = st.radio("Review mode", ["Inspect one wafer", "Screen sample batch", "Upload my wafers"], horizontal=True)
    with st.expander("Analysis settings"):
        method = st.selectbox("Inspection method", list(METHODS), index=1, format_func=METHODS.get)
    try:
        if mode == "Upload my wafers":
            inspect_uploads(method)
            return
        ids, maps, labels = load_examples()
        if mode == "Screen sample batch":
            review_batch(ids, maps, sample_flags(method), method, labels)
            return
        left, right = st.columns([1, 1.3], gap="large")
        with left:
            pos = st.selectbox("Wafer to inspect", range(len(ids)), format_func=lambda i: f"Wafer {ids[i]}")
            wafer = maps[pos].reshape(52, 52)
            angle = st.selectbox("Viewing angle", [0, 90, 180, 270],
                                 format_func=lambda a: "Original orientation" if a == 0 else f"{a}° counterclockwise")
            rotated = np.ascontiguousarray(np.rot90(wafer, angle // 90))
            flags = predict_flags(method, rotated[None, ..., None], load_patterns())
            st.markdown("**Model prediction**")
            st.write(describe(flags))
            sample_file = io.BytesIO()
            Image.fromarray(COLORS[wafer]).save(sample_file, format="PNG")
            st.download_button("Download original wafer PNG", sample_file.getvalue(), f"wafer_{ids[pos]}.png", "image/png")
        with right:
            wafer_detail(f"Wafer {ids[pos]}", rotated, flags, labels[pos])
            for name, detail, selected in zip(DEFECTS, DESCRIPTIONS, flags):
                if selected:
                    st.caption(f"{name} · {detail}")
    except (OSError, ValueError) as error:
        st.error(f"Could not open the wafer or its saved model: {error}")


if __name__ == "__main__":
    main()
