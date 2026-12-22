import sys
from typing import Dict
from Utils import utils
from Utils import colors


def get_house_column(row : Dict[str, str]) -> str :
    """Reads the 'Hogwarts House' column while ignoring leading/trailing spaces."""
    for key, val in row.items() :
        if key.strip() == "Hogwarts House" :
            return val.strip() if val is not None else ""
    return ""

def get_index_column(row : Dict[str, str]) -> str :
    """Reads the 'Index' column while ignoring leading/trailing spaces."""
    for key, val in row.items() :
        if key.strip() == "Index" :
            return val.strip() if val is not None else ""
    return ""

def evaluate_predictions(truth_path : str, pred_path : str) -> None :
    _, truth_rows = utils.load_csv(truth_path)
    _, pred_rows = utils.load_csv(pred_path)

    truth_by_idx : Dict[str, str] = {}
    for row in truth_rows :
        idx = get_index_column(row)
        house = get_house_column(row)
        if idx != "" and house != "" :
            truth_by_idx[idx] = house

    pred_by_idx : Dict[str, str] = {}
    for row in pred_rows :
        idx = get_index_column(row)
        house = get_house_column(row)
        if idx != "" :
            pred_by_idx[idx] = house

    total = 0
    correct = 0
    per_house : Dict[str, Dict[str, int]] = {}

    for idx, true_house in truth_by_idx.items() :
        if idx not in pred_by_idx :
            continue

        pred_house = pred_by_idx[idx]
        if true_house not in per_house :
            per_house[true_house] = {"correct" : 0, "total" : 0}

        per_house[true_house]["total"] += 1
        total += 1

        if pred_house == true_house :
            per_house[true_house]["correct"] += 1
            correct += 1

    if total == 0 :
        print(
            f"{colors.Red}Error: no matching indices with valid labels found.{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    precision = (correct / total) * 100.0
    status_color = colors.BrightGreen if precision >= 98.0 else colors.BrightRed
    status_label = "PASS (>= 98%)" if precision >= 98.0 else "BELOW 98%"

    print(f"\n{colors.Bold}{colors.Cyan}=== Model Evaluation ==={colors.Reset}")
    print(f"Compared rows : {total}")
    print(f"Correct       : {correct} / {total}")
    print(
        f"Precision      : {colors.Bold}{status_color}{precision:.2f}% ({status_label}){colors.Reset}"
    )

    print(f"\n{colors.Bold}Breakdown by house:{colors.Reset}")
    for house, stats in sorted(per_house.items()) :
        h_acc = (stats["correct"] / stats["total"]) * 100.0
        h_color = colors.Green if h_acc >= 98.0 else colors.Yellow
        print(
            f"  {house:<12} : {h_color}{stats['correct']:>4} / {stats['total']:<4} "
            f"({h_acc:6.2f}%){colors.Reset}"
        )
    print()

def main() -> None :
    if len(sys.argv) != 3 :
        print(
            f"{colors.Red}{colors.Deny} Error wrong args \n"
            f"{colors.Yellow}Try : python3 -m Utils.precision <dataset_truth.csv> <houses.csv>{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    truth_path = sys.argv[1]
    pred_path = sys.argv[2]

    try :
        evaluate_predictions(truth_path, pred_path)
    except FileNotFoundError as err :
        print(f"{colors.Red}{colors.Deny} Error : file not found -> {err}{colors.Reset}", file=sys.stderr,)
        sys.exit(1)

if __name__ == "__main__" :
    main()
