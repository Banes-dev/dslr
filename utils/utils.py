import csv
from typing import Dict, Tuple, List, Optional


HOUSE_COLORS = {
    "Gryffindor" : "#d62728",  # Red
    "Hufflepuff" : "#f1c40f",  # Yellow
    "Ravenclaw"  : "#1f77b4",  # Blue
    "Slytherin"  : "#2ca02c",  # Green
}

# To Do after stats
SELECTED_SUBJECTS : List[str] = [
    "Astronomy",
    "Herbology",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Charms",
    "Flying",
    # No Arithmancy and Care of Magical Creatures, exclude by histogram because they have homogenous result between house
    # No Defense Against the Dark Arts, we keep Astronomy, we can see in scatter_plot than Defence and Astronomy has the same result/value, we keep only one for faster and cleaner training
]

def load_csv(filepath : str) -> Tuple[List[str], List[Dict[str, str]]] : 
    """
    Lit un fichier CSV et retourne :
      - headers : la liste des noms de colonnes (std::vector<std::string>)
      - rows    : la liste des lignes, chacune étant un dict {colonne: valeur_brute}
    """
    with open(filepath, mode="r", encoding="utf-8", newline="") as f : 
        reader = csv.DictReader(f)
        headers = list(reader.fieldnames) if reader.fieldnames else []
        rows = [row for row in reader]
    return headers, rows

def try_parse_float(value: Optional[str]) -> Optional[float] :
    """
    Tente de convertir une string en float (équivalent std::stod dans un try/catch).
    Retourne None si la cellule est vide ou non numérique.
    """
    if value is None :
        return None
    cleaned = value.strip()
    if cleaned == "" or cleaned.lower() == "nan" :
        return None
    try :
        return float(cleaned)
    except ValueError :
        return None

NON_FEATURE_COLS = {
    "Index",
    "Hogwarts House",
    "First Name",
    "Last Name",
    "Birthday",
    "Best Hand",
}

def get_numeric_columns(headers : List[str], rows : List[Dict[str, str]], exclude : Optional[set] = None ) -> Dict[str, List[Optional[float]]] :
    """
    Isole les colonnes numériques en convertissant chaque cellule en float ou None.
    Ignore automatiquement les colonnes listées dans `exclude` (ou NON_FEATURE_COLS si None)
    et les colonnes qui ne contiennent aucun nombre valide.
    """
    ignored = NON_FEATURE_COLS if exclude is None else exclude
    numeric_data : Dict[str, List[Optional[float]]] = {}

    for col in headers :
        if col in ignored :
            continue

        values: List[Optional[float]] = []
        valid_count = 0

        for row in rows :
            parsed = try_parse_float(row.get(col))
            values.append(parsed)
            if parsed is not None:
                valid_count += 1

        # Keep the colum only if she have a num valid value
        if valid_count > 0 :
            numeric_data[col] = values

    return numeric_data


def drop_none(values : List[Optional[float]]) -> List[float] :
    """
    Retire tous les None d'une colonne (pratique pour describe.py).
    En C++, ce serait un std::copy_if qui filtre les std::optional vides.
    """
    return [v for v in values if v is not None]
