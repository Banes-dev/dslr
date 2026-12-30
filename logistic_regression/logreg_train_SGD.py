import sys
from typing import Dict, List, Tuple
import numpy as np
from utils import utils
from utils import colors


def load_dataset(filepath : str) -> Tuple[List[str], List[Dict[str, str]]] :
    try :
        return utils.load_csv(filepath)
    except FileNotFoundError :
        print(
            f"{colors.Red}{colors.Deny} Error : file {colors.Cyan}'{filepath}'{colors.Red} not found{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)
    except PermissionError :
        print(
            f"{colors.Red}{colors.Deny} Error : permission denied for {colors.Cyan}'{filepath}'{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as err :
        print(
            f"{colors.Red}{colors.Deny} Error : unexpected CSV error -> {err}{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

def csv_traitement(headers : List[str], rows : List[Dict[str, str]]) -> Tuple[List[List[float]], np.ndarray] :
    """
    Extrait les notes des matières définies dans utils.SELECTED_SUBJECTS
    ainsi que la colonne 'Hogwarts House'.
    """
    missing_cols = [col for col in utils.SELECTED_SUBJECTS if col not in headers]
    if missing_cols :
        print(
            f"{colors.Red}{colors.Deny} Error : missing selected subject column(s) : {missing_cols}{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    tab_string : List[str] = []
    array_notes_eleve : List[List[float]] = []

    for row in rows :
        tab_string.append(row.get("Hogwarts House", "").strip())
        notes : List[float] = []
        for subject in utils.SELECTED_SUBJECTS :
            parsed = utils.try_parse_float(row.get(subject))
            notes.append(parsed if parsed is not None else np.nan)
        array_notes_eleve.append(notes)

    if not array_notes_eleve :
        print(
            f"{colors.Red}{colors.Deny} Error : dataset is empty{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    return array_notes_eleve, np.array(tab_string)

def ft_MinMaxMoyenne(notes : np.ndarray) -> Tuple[List[float], List[float], List[float]] :
    n_features = len(notes[0])
    my_max = [float("-inf")] * n_features
    my_min = [float("inf")] * n_features
    moyenne = [0.0] * n_features
    length = [0] * n_features

    for row in notes :
        for count, val in enumerate(row) :
            if not np.isnan(val) :
                note = float(val)
                if note > my_max[count] :
                    my_max[count] = note
                if note < my_min[count] :
                    my_min[count] = note
                moyenne[count] += note
                length[count] += 1

    for count in range(n_features) :
        if length[count] > 0 :
            moyenne[count] = moyenne[count] / length[count]
        else :
            moyenne[count] = 0.0

    return my_min, my_max, moyenne

def ft_x_addNan_to_noteMoyenne(notes : np.ndarray, moyenne : List[float]) -> None :
    for length in range(len(notes)) :
        for count in range(len(notes[length])) :
            if np.isnan(notes[length][count]) :
                notes[length][count] = moyenne[count]

def ft_ecartType(moyenne : List[float], notes : np.ndarray) -> List[float] :
    n_features = len(notes[0])
    ecartType = [0.0] * n_features
    length = len(notes)

    for row in notes :
        for count, val in enumerate(row) :
            ecartType[count] += (val - moyenne[count]) ** 2

    for count in range(n_features) :
        variance = ecartType[count] * (1 / length)
        ecartType[count] = float(np.sqrt(variance))

    return ecartType

def ft_standardise(moyenne: np.array, ecartType: np.array, notes: np.array) -> np.array:
    ligne = 0
    notes_normaliser = notes.copy()
    for i in notes:
        count = 0
        for n in i:
            notes_normaliser[ligne][count] = (n - moyenne[count]) / ecartType[count]
            count += 1
        ligne += 1
    return notes_normaliser

def ft_suite(tab: tuple, binaire: int, moyenne2: np.array):
    Gryffindor_binary = []
    Hufflepuff_binary = []
    Slytherin_binary = []
    Ravenclaw_binary = []
    for house in tab[1]:
        if (house == "Gryffindor"):
            Gryffindor_binary.append(1)
            Hufflepuff_binary.append(0)
            Slytherin_binary.append(0)
            Ravenclaw_binary.append(0)
        elif (house == "Ravenclaw"):
            Gryffindor_binary.append(0)
            Hufflepuff_binary.append(0)
            Slytherin_binary.append(0)
            Ravenclaw_binary.append(1)
        elif (house == "Slytherin"):
            Gryffindor_binary.append(0)
            Hufflepuff_binary.append(0)
            Slytherin_binary.append(1)
            Ravenclaw_binary.append(0)
        elif (house == "Hufflepuff"):
            Gryffindor_binary.append(0)
            Hufflepuff_binary.append(1)
            Slytherin_binary.append(0)
            Ravenclaw_binary.append(0)
        else:
            Gryffindor_binary.append(0)
            Hufflepuff_binary.append(0)
            Slytherin_binary.append(0)
            Ravenclaw_binary.append(0)

    houses = {
        "Gryffindor": np.array(Gryffindor_binary),
        "Hufflepuff": np.array(Hufflepuff_binary),
        "Slytherin": np.array(Slytherin_binary),
        "Ravenclaw": np.array(Ravenclaw_binary)
    }


    X = np.array(tab[0], dtype=float)
    MinMaxMoyenne = ft_MinMaxMoyenne(X)
    if (binaire == 0):
        ft_x_addNan_to_noteMoyenne(X, MinMaxMoyenne[2])
    else:
        ft_x_addNan_to_noteMoyenne(X, moyenne2)
    ecartType = ft_ecartType(MinMaxMoyenne[2], X)
    return houses, X, MinMaxMoyenne[2], ecartType

def ft_X_standardisation(X: np.array, moyenne: np.array, ecartType: np.array) -> np.array:

    X_standardise = ft_standardise(moyenne, ecartType, X)
    X_standardise = np.column_stack((np.ones(X_standardise.shape[0]), X_standardise))
    return X_standardise

def sigmoide(z: float) -> float:
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def predict_maison(X: np.array, O: list, eleve: int) ->np.array:
    epsilon = 1e-15
    z = 0
    count = 0
    for notes in X[eleve]:
        z += notes * O[count]
        count += 1
    predict = np.clip(sigmoide(z), epsilon, 1 - epsilon)
    return np.array(predict)

def predict_maison_boucle(X: np.array, O: list) ->np.array:
    epsilon = 1e-15
    prediction = []
    for eleves in X:
        z = 0
        count = 0
        for notes in eleves:
            z += notes * O[count]
            count+= 1
        predict = np.clip(sigmoide(z), epsilon, 1 - epsilon)
        prediction.append(predict)
    return np.array(prediction) 

def predict(X: np.array, poids: dict) ->dict:

    predictions = {"Gryffindor": predict_maison_boucle(X, poids["Gryffindor"])}
    predictions["Ravenclaw"] = predict_maison_boucle(X, poids["Ravenclaw"])
    predictions["Slytherin"] = predict_maison_boucle(X, poids["Slytherin"])
    predictions["Hufflepuff"] = predict_maison_boucle(X, poids["Hufflepuff"])

    return predictions

def ft_calcul_cout(maison: np.array, predictions: float, eleve: int) ->float:
    m = len(maison)
    Y = maison[eleve]
    count = -(Y * np.log(predictions) + (1 - Y) * np.log(1 - predictions)) / m 
    return count

def ft_calcul_gradients(X: np.array, y: np.array, predictions: float, eleve: int) -> list:
    gradient = []

# pour les 14 poids
    for count in range(X.shape[1]):
        gradient_temp = 0
        # pour chaque eleves
        erreur = predictions - y[eleve]
        gradient_temp += erreur * X[eleve][count]

        gradient.append(gradient_temp)

    return gradient

def ft_calcul_gradient_for_house(X: np.array, house: dict, predictions: dict) -> dict:
    gradients = {"Gryffindor": ft_calcul_gradients(X, house["Gryffindor"], predictions["Gryffindor"])}
    gradients["Ravenclaw"] = ft_calcul_gradients(X, house["Ravenclaw"], predictions["Ravenclaw"])
    gradients["Slytherin"] = ft_calcul_gradients(X, house["Slytherin"], predictions["Slytherin"])
    gradients["Hufflepuff"] = ft_calcul_gradients(X, house["Hufflepuff"], predictions["Hufflepuff"])

    return gradients

def ft_update_poids(poids: list, gradients: list, learning_rate: float) -> list:

    for i in range(len(poids)):
        poids[i] -= learning_rate * gradients[i]

    return poids



def ft_train(houses: dict, X: np.array, moyenne: np.array, ecartType: float, iterations: int = 10, learning_rate: float = 0.01) -> dict:
    poid = [0.] * len(X[0])
    poids = {"Gryffindor": poid}
    poids["Ravenclaw"] = poid.copy()
    poids["Slytherin"] = poid.copy()
    poids["Hufflepuff"] = poid.copy()
    m = len(X)

    for maison in houses :
        print(f"{colors.Bold}{colors.Cyan}Training (SGD) : {maison}{colors.Reset}")
        for i in range(iterations) :
            for eleves in range(m) :
                predictions = predict_maison(X, poids[maison], eleves)
                cout = ft_calcul_cout(houses[maison], predictions, eleves)
                gradients = ft_calcul_gradients(X, houses[maison], predictions, eleves)
                poids[maison] = ft_update_poids(poids[maison], gradients, learning_rate)
            if i % 1 == 0 :
                print(f"  {colors.Dim}iteration : {i:>4} | cost : {cout:.6f}{colors.Reset}")

    return poids

def ft_write_in_txt(poids : dict, moyenne : List[float], ecartType : List[float], output_path : str = "logistic_regression/weight.txt") -> None :
    try :
        with open(output_path, "w", encoding="utf-8") as file :
            for house in poids :
                file.write(house)
                for val in poids[house] :
                    file.write(f",{val}")
                file.write("\n")
            file.write("moyenne")
            for moy in moyenne :
                file.write(f",{moy}")
            file.write("\n")
            file.write("ecartType")
            for ecart in ecartType :
                file.write(f",{ecart}")
            file.write("\n")
        print(f"{colors.Green}{colors.Valid} Weights saved to {colors.Cyan}'{output_path}'{colors.Reset}")
    except OSError as err :
        print(
            f"{colors.Red}{colors.Deny} Error : cannot write weights to {colors.Cyan}'{output_path}'{colors.Red} -> {err}{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

"""
Stochastic Gradient Descent
on fait les calculs de probabiltes, de poids, de gradient, un eleve a la fois
"""
def main() -> int :
    filepath = sys.argv[1] if len(sys.argv) == 2 else "datasets/dataset_train.csv"
    if len(sys.argv) > 2 :
        print(
            f"{colors.Red}{colors.Deny} Error : wrong args\n"
            f"{colors.Yellow}Try : python3 -m logistic_regression.logreg_train_SGD <dataset_train.csv>{colors.Reset}",
            file=sys.stderr,
        )
        return 1

    headers, rows = load_dataset(filepath)
    print(f"{colors.Green}{colors.Valid} Loaded {len(rows)} rows using {len(utils.SELECTED_SUBJECTS)} selected subjects from utils/utils.py{colors.Reset}")
    houses, X, moyenne, ecartType = ft_suite(csv_traitement(headers, rows), 0, 0)
    X_standardise = ft_X_standardisation(X, moyenne, ecartType)
    poids = ft_train(houses, X_standardise, moyenne, ecartType)
    ft_write_in_txt(poids, moyenne, ecartType)
    return 0

if __name__ == '__main__':
    sys.exit(main())