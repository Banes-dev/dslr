import sys
import csv
import numpy as np
from logreg_train import ft_load_csv, csvTraitement

def main():
    csvFile = ft_load_csv("dataset_test.csv")
    houses, X_standardise, moyenne, ecartType = ft_suite(csvTraitement(csvFile))
    ft_train(houses, X_standardise, moyenne, ecartType)
    return (0)

if __name__ == '__main__':
    sys.exit(main())