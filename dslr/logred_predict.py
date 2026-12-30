import sys
import csv
import numpy as np
import argparse
from logreg_train import ft_load_csv, ft_suite, csvTraitement, ft_X_standardisation, predict


def ft_extract_txt(path: str) -> list:

    try:
        with open(path, "r", encoding='utf-8') as file:
            fichier = []
            ligne = file.readline()
            while (ligne):
                fichier.append(ligne)
                ligne = file.readline()
            return fichier
    except FileNotFoundError:
        print("FileNotFoundError: the path is bad")
        sys.exit(1)
    except PermissionError:
        print("PermissionError")
        sys.exit(1)
    except Exception as e:
        print(f"unexpcted open file error: {e}")
        sys.exit(1)

def ft_extract_weight(weight_raw: list) -> dict:
    weight = {}
    for ligne in weight_raw:
        sub_ligne = ligne.split(",")
        temp = []
        count = 0
        for w in sub_ligne:
            if count > 0:
                temp.append(float(w))
            count += 1
        weight[sub_ligne[0]] = temp
    return weight

def ft_result_maison(prediction:dict) -> list:
    tab = []
    for house in prediction:
        home = house
        count = 0
        for i in prediction[house]:
            probabilite = float(i)
            if (house == "Gryffindor"):
                temp = [probabilite, "Gryffindor"]
                tab.append(temp)
            else:
                if (probabilite >= tab[count][0]):
                    tab[count][0] = probabilite
                    tab[count][1] = house
            count += 1
    return tab

def ft_write_csv(result: list):
    try:
        with open("houses.csv", "w", newline="", encoding="utf-8") as file:
            length = 0
            file.write("Index,Hogwarts House\n")
            for house in result:
                file.write(str(length))
                file.write(",")
                file.write(str(house[1]))
                file.write("\n")
                length += 1      
    except Exception as e:
        print(f"result file : {e}")

def test_result(csvFile: list):
    house = ft_load_csv("houses.csv")
    m = len(house) - 1
    m2 = len(csvFile) - 1
    print("m ", m, " csvFile ", m2)
    erreur = 0
    for i in range(m):
        if(i >= 1 and (house[i][1] != csvFile[i][1])):
            print("erreur ", house[i][1], " ", csvFile[i][1])
            erreur += 1
    accurancy = (m - erreur) / m *100
    print("erreur ", erreur, " accurancy ", accurancy)

def main():
#    parser = argparse.ArgumentParser()
#    parser.add_argument("csv", help="this programme need a csv file")
#    args = parser.parse_args()

    weight_raw = ft_extract_txt("weight.txt")
    weight = ft_extract_weight(weight_raw)
#    csvFile = ft_load_csv(args.csv)
    csvFile = ft_load_csv("dataset_test2.csv")
    houses, X, moyenne, ecartType = ft_suite(csvTraitement(csvFile), 1, weight["moyenne"])
    X_standardise = ft_X_standardisation(X, weight["moyenne"], weight["ecartType"])

    predictions = predict(X_standardise, weight)
#    for house in predictions:
#        print("house ", house, "\n", predictions[house], "\n\n")
    result = ft_result_maison(predictions)
#    print(result)
    ft_write_csv(result)
    test_result(csvFile)
    return (0)

if __name__ == '__main__':
    sys.exit(main())