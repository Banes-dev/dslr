import sys
from typing import Dict, List
from utils import utils
from utils import colors
from utils import precision
from logistic_regression.logreg_train_mini_batch import (
    load_dataset,
    ft_suite,
    csv_traitement,
    ft_X_standardisation,
    predict,
)


def ft_extract_txt(path : str) -> List[str] :
    try :
        with open(path, "r", encoding="utf-8") as file :
            return [line.strip() for line in file if line.strip()]
    except FileNotFoundError :
        print(
            f"{colors.Red}{colors.Deny} Error : file {colors.Cyan}'{path}'{colors.Red} not found{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)
    except PermissionError :
        print(
            f"{colors.Red}{colors.Deny} Error : permission denied for {colors.Cyan}'{path}'{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as err :
        print(
            f"{colors.Red}{colors.Deny} Error : unexpected file error -> {err}{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

def ft_extract_weight(weight_raw : List[str]) -> Dict[str, List[float]] :
    weight : Dict[str, List[float]] = {}
    for ligne in weight_raw :
        sub_ligne = ligne.split(",")
        weight[sub_ligne[0]] = [float(w) for w in sub_ligne[1:]]

    if "moyenne" not in weight or "ecartType" not in weight :
        print(
            f"{colors.Red}{colors.Deny} Error : invalid weight file (missing moyenne/ecartType){colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    if len(weight["moyenne"]) != len(utils.SELECTED_SUBJECTS) :
        print(
            f"{colors.Red}{colors.Deny} Error : weight file expects {len(weight['moyenne'])} subjects, "
            f"but utils.SELECTED_SUBJECTS has {len(utils.SELECTED_SUBJECTS)}{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    return weight

def ft_result_maison(prediction : dict) -> List[List] :
    tab : List[List] = []
    for house in prediction :
        for count, val in enumerate(prediction[house]) :
            probabilite = float(val)
            if house == "Gryffindor" :
                tab.append([probabilite, "Gryffindor"])
            elif probabilite >= tab[count][0] :
                tab[count][0] = probabilite
                tab[count][1] = house
    return tab

def ft_write_csv(result : List[List], rows : List[Dict[str, str]], output_path : str = "logistic_regression/houses.csv") -> None :
    try :
        with open(output_path, "w", newline="", encoding="utf-8") as file :
            file.write("Index,Hogwarts House\n")
            for idx, house in enumerate(result) :
                row_index = rows[idx].get("Index", str(idx)).strip()
                file.write(f"{row_index},{house[1]}\n")
        print(f"{colors.Green}{colors.Valid} Predictions saved to {colors.Cyan}'{output_path}'{colors.Reset}")
    except OSError as err :
        print(
            f"{colors.Red}{colors.Deny} Error : cannot write predictions to {colors.Cyan}'{output_path}'{colors.Red} -> {err}{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

def main() -> int :
    if len(sys.argv) > 3 :
        print(
            f"{colors.Red}{colors.Deny} Error : wrong args\n"
            f"{colors.Yellow}Try : python3 -m logistic_regression.logreg_predict_mini_batch [dataset_test.csv] [weight.txt]{colors.Reset}",
            file=sys.stderr,
        )
        return 1

    csv_path = sys.argv[1] if len(sys.argv) >= 2 else "datasets/dataset_test.csv"
    weight_path = sys.argv[2] if len(sys.argv) == 3 else "logistic_regression/weight.txt"
    output_path = "logistic_regression/houses.csv"

    weight_raw = ft_extract_txt(weight_path)
    weight = ft_extract_weight(weight_raw)
    headers, rows = load_dataset(csv_path)
    print(f"{colors.Green}{colors.Valid} Loaded {len(rows)} rows using {len(utils.SELECTED_SUBJECTS)} selected subjects from utils/utils.py{colors.Reset}")

    _, X, _, _ = ft_suite(csv_traitement(headers, rows), 1, weight["moyenne"])
    X_standardise = ft_X_standardisation(X, weight["moyenne"], weight["ecartType"])

    predictions = predict(X_standardise, weight)
    result = ft_result_maison(predictions)
    ft_write_csv(result, rows, output_path)

    has_labels = any(row.get("Hogwarts House", "").strip() != "" for row in rows)
    if has_labels :
        precision.evaluate_predictions(csv_path, output_path)
    else :
        print(f"{colors.Yellow}Note : no ground-truth labels found in '{csv_path}', skipping accuracy evaluation.{colors.Reset}")
    return 0

if __name__ == "__main__" :
    sys.exit(main())
