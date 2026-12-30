import sys
import csv
import numpy as np
import argparse


def ft_load_csv(path: str) ->list:
    try:
        with open(path, newline='', encoding='utf-8') as file:
            myFile = list(csv.reader(file))
            return myFile
    except FileNotFoundError:
        print("FileNotFoundError: the path is bad")
        sys.exit(1)
    except PermissionError:
        print("PermissionError")
        sys.exit(1)
    except Exception as e:
        print(f"unexpcted open csv error: {e}")
        sys.exit(1)

def ft_filtre_nombre(notes: list) ->list:
    result = []
    for u in notes:
        if (u == "" or u == " "):
            result.append(np.nan)
        else:
            result.append(float(u))

    return result

# extraction des donnee du csv vers un tableau de note et un de maison
def csvTraitement(csvFile: list) -> tuple[np.ndarray, np.ndarray]:
    tab_string = []
    array_notes_eleve = []
    i = 1
    for ligne in csvFile:
        if (i > 1):
            tab_string.append(ligne[1])
            notes = [ligne[6], ligne[7], ligne[8], ligne[9], ligne[10], ligne[11], ligne[12], ligne[13], ligne[14], ligne[15], ligne[16], ligne[17], ligne[18]]
            notes_prores = ft_filtre_nombre(notes)
            array_notes_eleve.append(notes_prores)
        else:
            i += 1
    arr = np.array(tab_string)
    return array_notes_eleve, arr

def ft_MinMaxMoyenne(notes: np.array) -> tuple[np.array, np.array, np.array]:
    my_max = [float(notes[0][0]), float(notes[0][1]), float(notes[0][2]), float(notes[0][3]), float(notes[0][4]), float(notes[0][5]), 
    float(notes[0][6]), float(notes[0][7]), float(notes[0][8]), float(notes[0][9]), float(notes[0][10]), float(notes[0][11]), float(notes[0][12])]
    my_min = my_max.copy()
    moyenne = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    length = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    for i in notes:
        count = 0
        for n in i:
            if not np.isnan(n):
                note = float(n)
                if note > my_max[count]:
                    my_max[count] = note
                elif note < my_min[count]:
                    my_min[count] = note
                moyenne[count] += note
                length[count] += 1
            count += 1

    count = 0
    moyenne2 = moyenne.copy()
    for n in moyenne2:
        moyenne[count] = n / length[count]
        count += 1

    return my_min, my_max, moyenne

# ajoute la valeur moyenne pour remplacer nan
def ft_x_addNan_to_noteMoyenne(notes: np.array, moyenne: np.array):
    length = 0
    for i in notes:
        count = 0
        for n in i:
            if np.isnan(n):
                notes[length][count] = moyenne[count]
            count += 1
        length += 1

def ft_ecartType(moyenne: np.array, notes: np.array) -> np.array:
    ecartType = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    temp = 0
    length = 0
    for i in notes:
        count = 0
        for n in i:
            ecartType[count] += (n - moyenne[count]) ** 2
            count += 1
        length += 1

    count = 0
    for nb in ecartType:
        variance = nb * (1 / length)
        ecartType[count] = np.sqrt(variance)
        count += 1
    
    return ecartType

# utiliser pluto la standardisation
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

# creation de tableaux binaire pour les maisons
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
#            print("null")

    houses = {
        "Gryffindor": np.array(Gryffindor_binary),
        "Hufflepuff": np.array(Hufflepuff_binary),
        "Slytherin": np.array(Slytherin_binary),
        "Ravenclaw": np.array(Ravenclaw_binary)
    }


    X = np.array(tab[0], dtype=float)
    y = np.array(Gryffindor_binary)
    MinMaxMoyenne = ft_MinMaxMoyenne(X)
    if (binaire == 0):
        ft_x_addNan_to_noteMoyenne(X, MinMaxMoyenne[2])
    else:
        ft_x_addNan_to_noteMoyenne(X, moyenne2)
    ecartType = ft_ecartType(MinMaxMoyenne[2], X)
    return houses, X, MinMaxMoyenne[2], ecartType
"""
    print("Dimensions de X :", X.shape)
    print("Dimensions de y :", y.shape)
    print("Premières notes :")
    print(X[:5])
    print("Premières maisons :")
    print(y[:5])
    """

def ft_X_standardisation(X: np.array, moyenne: np.array, ecartType: np.array) -> np.array:

    X_standardise = ft_standardise(moyenne, ecartType, X)
#   on ajoute une colonne au tableau le biais en 1er colonne
    X_standardise = np.column_stack((np.ones(X_standardise.shape[0]), X_standardise))
#    print("notes normalise : ", X_standardise)
    return X_standardise

def sigmoide(z: float) -> float:
    # np.clip borne le tableau pour eviter les valeurs extremes
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

# transforme les resulats en probabilité / une prediction par eleve
# calcule une probabilité à partir des notes d'un élève et des poids appris par mon modèle
# z = XO + b      b = biais  X notes standardise     O poids des matières par maisons
# puis p = o(z)   o = fonction sigmoide
def predict_maison(X: np.array, O: list) ->np.array:
#    b = X[ligne][0]
#    z = X * O + b
#permet de borner la fonction et eviter les donnees aberantes pour optimiser le resultat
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

    predictions = {"Gryffindor": predict_maison(X, poids["Gryffindor"])}
    predictions["Ravenclaw"] = predict_maison(X, poids["Ravenclaw"])
    predictions["Slytherin"] = predict_maison(X, poids["Slytherin"])
    predictions["Hufflepuff"] = predict_maison(X, poids["Hufflepuff"])

    return predictions

def ft_calcul_cout(maison: np.array, predictions: np.array) ->float:
#    for Y in griffondor:
#        count += -(Y * np.log(predictions[ligne]) + (1 - Y) * np.log(1 - predictions[ligne])) / m
    m = len(maison)
    ligne = 0
    count = 0

    for Y in maison:
        count += -(Y * np.log(predictions[ligne]) + (1 - Y) * np.log(1 - predictions[ligne])) / m
        ligne += 1 
    return count

# m = nb d'eleves     y = les vrais maisons du tableaux binaire   p = les probabilités -> predict
# mesure à quel point les probabilités calculées par le modèle sont éloignées des résultats attendus = erreur
def fonction_de_cout(y: dict, predictions: np.array) ->dict:
    griffondor = y["Gryffindor"]
    certdaigle = y["Ravenclaw"]
    serpentar = y["Slytherin"]
    poufsouffle = y["Hufflepuff"]

    cout = {} 
    cout["Gryffindor"] = ft_calcul_cout(griffondor, predictions["Gryffindor"])
    cout["Ravenclaw"] = ft_calcul_cout(certdaigle, predictions["Ravenclaw"])
    cout["Slytherin"] = ft_calcul_cout(serpentar, predictions["Slytherin"])
    cout["Hufflepuff"] = ft_calcul_cout(poufsouffle, predictions["Hufflepuff"])

    return cout

"""
ici calcul du gradient grace a Batch Gradient Descent
on calcul le gradient sur tous les eleves
"""
def ft_calcul_gradients(X: np.array, y: np.array, predictions: np.array) -> list:
    m = len(y)
    gradient = []

# pour les 14 poids
    for count in range(X.shape[1]):
        gradient_temp = 0
        # pour chaque eleves
        for length in range(m):
            erreur = predictions[length] - y[length]
            gradient_temp += erreur * X[length][count]

        gradient_temp /= m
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
#        print("i ", i, " len(poids) ", len(poids), " gradient i ", gradients[i])
        poids[i] -= learning_rate * gradients[i]

    return poids



def ft_train(houses: dict, X: np.array, moyenne: np.array, ecartType: float, iterations: int = 1000, learning_rate: float = 0.01) -> dict:
#    n = 14
    poid = [0.] * len(X[0])
    poids = {"Gryffindor": poid}
    poids["Ravenclaw"] = poid.copy()
    poids["Slytherin"] = poid.copy()
    poids["Hufflepuff"] = poid.copy()

#    predictions = predict(X, poids)
#    print("predictions", predictions)
#    print("houses ", houses)
#    couts = fonction_de_cout(houses, predictions)
#    print("fonction de cout ", couts)
#    print(ft_calcul_gradient_for_house(X, houses, predictions))

    # entrainement pour chaques maisons
    for maison in houses:

        print("entrainement : ", maison)
        for i in range(iterations):
            
            predictions = predict_maison(X, poids[maison])
            cout = ft_calcul_cout(houses[maison], predictions)
            gradients = ft_calcul_gradients(X, houses[maison], predictions)
            poids[maison] = ft_update_poids(poids[maison], gradients, learning_rate)

            if i % 100 == 0:
                print("iteration : ", i, "Cout : ", cout)

    return poids

def ft_write_in_txt(poids: dict, moyenne: np.array, ecartType: np.array):
#    print("poids ", poids, "\n")
#    print("moyenne ", moyenne, "\n")
#    print("ecartType", ecartType, "\n")

    try:
        with open("weight.txt", "w", encoding="utf-8") as file:
            for house in poids:
                file.write(house)
                for i in poids[house]:
                    file.write(",")
                    file.write(str(i))
                file.write("\n")
            file.write("moyenne")
            for moy in moyenne:
                file.write(",")
                file.write(str(moy))
            file.write("\n")
            file.write("ecartType")
            for ecart in ecartType:
                file.write(",")
                file.write(str(ecart))
            file.write("\n")
    except:
        print("weight file : EROOR")


def main():
#    parser = argparse.ArgumentParser()
#    parser.add_argument("csv", help="this programme need a csv file")
#    args = parser.parse_args()

#    csvFile = ft_load_csv(args.csv)
    csvFile = ft_load_csv("dataset_train2.csv")
    houses, X, moyenne, ecartType = ft_suite(csvTraitement(csvFile), 0, 0)
    X_standardise = ft_X_standardisation(X, moyenne, ecartType)
    poids = ft_train(houses, X_standardise, moyenne, ecartType)
    ft_write_in_txt(poids, moyenne, ecartType)
    return (0)

if __name__ == '__main__':
    sys.exit(main())