# Wafer defect inspector

This project classifies 52 × 52 semiconductor wafer maps from MixedWM38. Each cell records background (0), a passing chip (1), or a failing chip (2). The Streamlit app displays a wafer, lets you rotate it, and compares three saved CNNs. You can inspect a labeled validation example or upload a headerless 52 × 52 CSV containing only 0, 1 and 2.

## Run the demo

Extract the entire ZIP and open the wafer_project directory in VS Code. Use Python 3.12. From a terminal in that directory, run:

    python -m venv .venv

Activate it using one of the following commands:

    # Windows PowerShell
    .\.venv\Scripts\Activate.ps1

    # Ubuntu / WSL
    source .venv/bin/activate

Then run:

    python -m pip install -r requirements.txt
    python -m streamlit run wafer_app.py

Open the local URL printed in the terminal. The saved checkpoints support CPU inference. For NVIDIA training on WSL2 with a working NVIDIA driver, install requirements-gpu.txt instead. The packaging script also records the installed versions of the direct dependencies in environment-versions.txt when available.

## Data and model files

- data/MixedWM38.npz holds the original maps and defect labels. If omitted from the ZIP, download the original NPZ from the authors and put it at this path: https://github.com/Junliangwangdhu/WaferMap
- data/wafer_split_v1.npz holds the fixed train, validation and test indices and the class-to-defect lookup table.
- results/run2/best_model.keras, results/run3/best_model.keras and results/run4/best_model.keras are the checkpoints used by the app.
- The ZIP also includes available project scripts, notebooks, training histories, and evaluation CSVs. Model training is optional for the demo.

## Experiments

| Run | Input and training | Output |
| --- | --- | --- |
| 1 | Single-channel raw wafer maps | One of 38 combinations |
| 2 | Three binary input channels | One of 38 combinations |
| 3 | Run 2 with quarter-turn rotations and flips | One of 38 combinations |
| 4 | Run 3 with eight sigmoid outputs | Eight defect flags, threshold 0.5 |

The split contains 25,823 training, 5,533 validation and 5,534 test wafers after filtering invalid maps and removing exact duplicates. On validation maps rotated by 180°, Run 2 scored 42.24% accuracy and Run 3 scored 89.59%. On the original test maps, Run 3 achieved 89.72% exact-match accuracy and Run 4 achieved 87.33%. On the 600 test wafers with four defects, Run 4 correctly classified 515 and Run 3 correctly classified 500. Exact match requires every predicted defect flag to match the label.

## Reproduce the evaluations

From the extracted project directory, run:

    python check_rotations.py
    python final_test.py

The first command compares the Run 2 and Run 3 checkpoints on rotated validation wafers. The second evaluates Run 3 and Run 4 on the saved test split. The UI uses validation examples for the interactive demonstration.

Dataset credit: J. Wang et al., “Deformable Convolutional Networks for Efficient Mixed-type Wafer Defect Pattern Recognition,” IEEE Transactions on Semiconductor Manufacturing, DOI 10.1109/TSM.2020.3020985.
