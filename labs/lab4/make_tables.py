"""
Draws one results table per report section as a PNG, for pasting into OneNote.

Fountain tables (Tasks 1-2) use the numbers from runs/results.md.
Task 3 tables are read from runs_custom/results.csv, one per subject.

Usage:
    python make_tables.py      # saves to tables/
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUTPUT_DIR = Path("tables")
CUSTOM_RESULTS_CSV = Path("runs_custom/results.csv")   # written by compare_custom_datasets.py
VARIANT_LABELS = {
    "images": "All images",
    "images-half": "First half",
    "images-downsampled": "Every other image",
}
HEADER_COLOUR = "#2f3b52"
STRIPE_COLOUR = "#f2f4f7"
HIGHLIGHT_COLOUR = "#fff4d6"   # used for the default-settings row

FOUNTAIN_COLUMNS = ["max_num_features", "max_image_size", "Time (s)", "Reproj. error (px)", "3D points"]

TABLES = {
    "table1_features": {
        "title": "Task 1: varying max_num_features (Fountain, all 11 images registered)",
        "columns": FOUNTAIN_COLUMNS,
        "rows": [
            ["500", "640", "13.8", "1.00", "802"],
            ["1000 (default)", "640", "18.7", "0.83", "1,639"],
            ["2000", "640", "32.2", "0.67", "3,606"],
            ["4000", "640", "34.7", "0.66", "4,019"],
        ],
        "highlight_row": 1,
    },
    "table2_resolution": {
        "title": "Task 2: varying max_image_size (Fountain, all 11 images registered)",
        "columns": FOUNTAIN_COLUMNS,
        "rows": [
            ["1000", "320", "12.1", "1.04", "921"],
            ["1000", "640 (default)", "18.5", "0.84", "1,646"],
            ["1000", "1280", "30.6", "0.83", "1,586"],
            ["1000", "2048", "58.2", "0.73", "1,670"],
        ],
        "highlight_row": 1,
    },
    "table3_interaction": {
        "title": "Features vs resolution: each setting limits the other (Fountain)",
        "columns": FOUNTAIN_COLUMNS,
        "rows": [
            ["1000", "320", "12.1", "1.04", "921"],
            ["1000", "3072", "139.2", "0.68", "1,772"],
            ["16000", "320", "6.1", "1.04", "927"],
            ["16000", "3072", "231.4", "0.33", "23,812"],
        ],
        "highlight_row": None,
    },
    "table4_best_vs_default": {
        "title": "Default settings vs best result (Fountain)",
        "columns": ["Settings", "Time (s)", "Reproj. error (px)", "3D points"],
        "rows": [
            ["1000 features, 640 px (default)", "18.7", "0.83", "1,639"],
            ["8000 features, 2048 px", "77.4", "0.40", "14,941"],
            ["16000 features, 3072 px", "231.4", "0.33", "23,812"],
            ["32000 features, 3072 px", "243.3", "0.33", "25,889"],
            ["32000 features, 3072 px, peak_threshold = 0.002", "360.7", "0.36", "48,141"],
        ],
        "highlight_row": 0,
    },
}


def draw_table(output_path, title, columns, rows, highlight_row):
    """
    Draws a styled table and saves it as a PNG.

    Args:
        output_path: where to save the image
        title: text shown above the table
        columns: header labels
        rows: list of row value lists (strings)
        highlight_row: index of a row to tint (e.g. the default settings), or None
    """
    # Size the figure from the amount of content
    figure_width = max(8, 1.9 * len(columns) + 1.5 * (len(rows[0][0]) > 20))
    figure_height = 0.42 * (len(rows) + 1)
    figure, axis = plt.subplots(figsize=(figure_width, figure_height))
    axis.axis("off")

    table = axis.table(cellText=rows, colLabels=columns, loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.6)
    table.auto_set_column_width(list(range(len(columns))))

    # Style header, stripes and highlighted row
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d5dd")
        if row_index == 0:
            cell.set_facecolor(HEADER_COLOUR)
            cell.set_text_props(color="white", weight="bold")
        elif highlight_row is not None and row_index - 1 == highlight_row:
            cell.set_facecolor(HIGHLIGHT_COLOUR)
        elif row_index % 2 == 0:
            cell.set_facecolor(STRIPE_COLOUR)

    axis.set_title(title, fontsize=12, weight="bold", pad=6)
    figure.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Saved {output_path}")


def add_own_dataset_tables(tables):
    """
    Adds one Task 3 table per subject, read from runs_custom/results.csv.

    Args:
        tables: dict of table definitions to add to
    """
    if not CUSTOM_RESULTS_CSV.exists():
        print(f"No {CUSTOM_RESULTS_CSV} yet – run compare_custom_datasets.py --force first")
        return
    with open(CUSTOM_RESULTS_CSV, newline="") as csv_file:
        result_rows = [row for row in csv.DictReader(csv_file) if row.get("subject")]

    # Group runs by subject, in full / half / every-other order
    for subject in sorted({row["subject"] for row in result_rows}):
        subject_rows = sorted(
            (row for row in result_rows if row["subject"] == subject),
            key=lambda row: list(VARIANT_LABELS).index(row["variant"]) if row["variant"] in VARIANT_LABELS else 99,
        )
        first_row = subject_rows[0]
        table_rows = []
        for row in subject_rows:
            if not row.get("registered_images"):
                registered_text, error_text, points_text = "failed", "-", "0"
            else:
                registered_text = f"{row['registered_images']} / {row['input_images']}"
                error_text = f"{float(row['mean_reproj_error_px']):.2f}"
                points_text = f"{int(row['points3D']):,}"
            table_rows.append([
                VARIANT_LABELS.get(row["variant"], row["variant"]),
                registered_text,
                f"{float(row['total_s']):.1f}",
                error_text,
                points_text,
            ])

        tables[f"table_task3_{subject.lower()}"] = {
            "title": (f"Task 3: {subject} dataset "
                      f"({first_row['max_num_features']} features, {first_row['max_image_size']} px)"),
            "columns": ["Images used", "Registered", "Time (s)", "Reproj. error (px)", "3D points"],
            "rows": table_rows,
            "highlight_row": 0,
        }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    add_own_dataset_tables(TABLES)
    for table_name, table in TABLES.items():
        draw_table(
            OUTPUT_DIR / f"{table_name}.png",
            table["title"], table["columns"], table["rows"], table["highlight_row"],
        )


if __name__ == "__main__":
    main()
