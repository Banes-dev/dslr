import sys
from typing import Dict, List
import matplotlib.pyplot as plt
from Utils import utils
from Utils import colors


def group_scores_by_house(rows : List[Dict[str, str]], courses : List[str]) -> Dict[str, Dict[str, List[float]]] :
    """
    Groups valid numeric scores by course and Hogwarts House.
    Structure: {course: {house: [scores...]}}
    """
    data : Dict[str, Dict[str, List[float]]] = {course : {house : [] for house in utils.HOUSE_COLORS} for course in courses}

    for row in rows :
        house = row.get("Hogwarts House", "").strip()
        if house not in utils.HOUSE_COLORS :
            continue

        for course in courses :
            val = utils.try_parse_float(row.get(course))
            if val is not None :
                data[course][house].append(val)

    return data

def plot_histograms(grouped_data : Dict[str, Dict[str, List[float]]]) -> None :
    courses = list(grouped_data.keys())
    n_courses = len(courses)
    cols = 4
    rows = (n_courses + cols - 1) // cols  # Ceiling division

    fig, axes = plt.subplots(rows, cols, figsize=(18, 4 * rows))
    axes_flat = axes.flatten()

    for idx, course in enumerate(courses) :
        ax = axes_flat[idx]
        for house, color in utils.HOUSE_COLORS.items() :
            scores = grouped_data[course][house]
            ax.hist(
                scores,
                bins=25,
                alpha=0.5,
                color=color,
                label=house,
                edgecolor="none",
            )
        ax.set_title(course, fontsize=10, fontweight="bold")
        ax.set_xlabel("Score", fontsize=8)
        ax.set_ylabel("Frequency", fontsize=8)
        ax.tick_params(labelsize=7)

    # Hide unused subplot slots
    for idx in range(n_courses, len(axes_flat)) :
        axes_flat[idx].axis("off")

    # Single shared legend for the whole figure
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=4, fontsize=10)
    fig.suptitle(
        "Score Distribution per Hogwarts House by Course",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

def main() -> None :
    filepath = sys.argv[1] if len(sys.argv) == 2 else "datasets/dataset_train.csv"
    try :
        headers, rows = utils.load_csv(filepath)
    except FileNotFoundError :
        print(
            f"{colors.Red}{colors.Deny} Error : file {colors.Cyan}'{filepath}'{colors.Red} not found{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    numeric_cols = utils.get_numeric_columns(headers, rows)
    grouped_data = group_scores_by_house(rows, list(numeric_cols.keys()))
    print(f"{colors.Green}{colors.Valid} Displaying histograms for {len(grouped_data)} courses...{colors.Reset}")
    plot_histograms(grouped_data)

if __name__ == "__main__" :
    main()
