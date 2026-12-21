import sys
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from Utils import utils
from Utils import colors


def extract_paired_scores(rows : List[Dict[str, str]], feature_x : str, feature_y : str) -> Dict[str, Tuple[List[float], List[float]]] :
    """
    Extracts aligned (x, y) score pairs grouped by Hogwarts House.
    Rows where either feature is missing are skipped.
    """
    paired : Dict[str, Tuple[List[float], List[float]]] = {house : ([], []) for house in utils.HOUSE_COLORS}

    for row in rows :
        house = row.get("Hogwarts House", "").strip()
        if house not in utils.HOUSE_COLORS :
            continue

        x_val = utils.try_parse_float(row.get(feature_x))
        y_val = utils.try_parse_float(row.get(feature_y))
        if x_val is not None and y_val is not None :
            paired[house][0].append(x_val)
            paired[house][1].append(y_val)

    return paired

def plot_scatter(paired_data : Dict[str, Tuple[List[float], List[float]]], feature_x : str, feature_y : str) -> None :
    plt.figure(figsize=(10, 7))

    for house, color in utils.HOUSE_COLORS.items() :
        xs, ys = paired_data[house]
        plt.scatter(xs, ys, c=color, label=house, alpha=0.65, edgecolors="none", s=25)

    plt.title(f"Scatter Plot : {feature_x} vs {feature_y}", fontsize=14, fontweight="bold")
    plt.xlabel(feature_x, fontsize=11)
    plt.ylabel(feature_y, fontsize=11)
    plt.legend(title="Hogwarts House")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()

def main() -> None :
    filepath = sys.argv[1] if len(sys.argv) == 2 else "datasets/dataset_train.csv"
    feature_x = "Astronomy"
    feature_y = "Defense Against the Dark Arts"

    try :
        _, rows = utils.load_csv(filepath)
    except FileNotFoundError :
        print(
            f"{colors.Red}{colors.Deny} Error : file {colors.Cyan}'{filepath}'{colors.Red} not found{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    paired = extract_paired_scores(rows, feature_x, feature_y)
    print(f"{colors.Green}{colors.Valid} Displaying scatter plot : {feature_x} vs {feature_y}...{colors.Reset}")
    plot_scatter(paired, feature_x, feature_y)

if __name__ == "__main__" :
    main()
