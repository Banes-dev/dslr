import sys
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
from Utils import utils
from Utils import colors


def shorten_label(name : str, max_len : int = 12) -> str :
    """Truncates long course names so axis labels stay readable."""
    if len(name) > max_len :
        return name[:max_len - 2] + ".."
    return name

def extract_clean_matrix(rows : List[Dict[str, str]], courses : List[str]) -> Dict[str, Dict[str, List[Optional[float]]]] :
    """
    Organizes aligned course scores per Hogwarts House.
    Keeps None values so row indices stay aligned across courses.
    Structure: {house: {course: [score_or_None, ...]}}
    """
    data : Dict[str, Dict[str, List[Optional[float]]]] = {house : {course : [] for course in courses} for house in utils.HOUSE_COLORS}

    for row in rows :
        house = row.get("Hogwarts House", "").strip()
        if house not in utils.HOUSE_COLORS :
            continue

        for course in courses :
            data[house][course].append(utils.try_parse_float(row.get(course)))

    return data

def plot_pair_plot(data : Dict[str, Dict[str, List[Optional[float]]]], courses : List[str]) -> None :
    n = len(courses)
    fig, axes = plt.subplots(n, n, figsize=(22, 16))

    for i, course_y in enumerate(courses) :
        for j, course_x in enumerate(courses) :
            ax = axes[i][j]

            # Diagonal: histogram per house
            if i == j :
                for house, color in utils.HOUSE_COLORS.items() :
                    vals = utils.drop_none(data[house][course_x])
                    ax.hist(vals, bins=15, alpha=0.5, color=color, edgecolor="none")
            # Off-diagonal: scatter plot (only keep aligned non-None pairs)
            else :
                for house, color in utils.HOUSE_COLORS.items() :
                    xs_raw = data[house][course_x]
                    ys_raw = data[house][course_y]
                    xs : List[float] = []
                    ys : List[float] = []

                    for x, y in zip(xs_raw, ys_raw) :
                        if x is not None and y is not None :
                            xs.append(x)
                            ys.append(y)

                    ax.scatter(xs, ys, c=color, s=1.5, alpha=0.5, edgecolors="none")

            # Clean ticks to keep the 13x13 grid readable
            if i < n - 1 :
                ax.set_xticklabels([])
            else :
                ax.set_xlabel(shorten_label(course_x), fontsize=7, rotation=30, ha="right")
                ax.tick_params(axis="x", labelsize=5)

            if j > 0 :
                ax.set_yticklabels([])
            else :
                ax.set_ylabel(shorten_label(course_y), fontsize=7, rotation=0, ha="right", va="center")
                ax.tick_params(axis="y", labelsize=5)

    # Shared legend for the 4 houses
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=house,
                   markerfacecolor=color, markersize=8)
        for house, color in utils.HOUSE_COLORS.items()
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        ncol=4,
        fontsize=10,
        frameon=True,
    )
    fig.suptitle(
        "Pair Plot of Hogwarts Courses",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )
    plt.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.08, wspace=0.12, hspace=0.12)
    plt.show()

def main() -> None :
    filepath = sys.argv[1] if len(sys.argv) == 2 else "datasets/dataset_train.csv"
    try :
        headers, rows = utils.load_csv(filepath)
    except FileNotFoundError :
        print(
            f"{colors.Red}{colors.Deny}Error : file {colors.Cyan}'{filepath}'{colors.Red} not found{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    numeric_cols = utils.get_numeric_columns(headers, rows)
    courses = list(numeric_cols.keys())
    data = extract_clean_matrix(rows, courses)

    print(f"{colors.Green}{colors.Valid} Generating pair plot for {len(courses)} courses (may take a few seconds)...{colors.Reset}")
    plot_pair_plot(data, courses)

if __name__ == "__main__" :
    main()
