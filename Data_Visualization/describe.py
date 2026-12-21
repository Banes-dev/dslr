import sys
from typing import Dict, List
import shutil
from Utils import utils
from Utils import colors


def my_count(values : List[float]) -> float :
    count = 0
    for _ in values :
        count += 1
    return float(count)

def my_sum(values : List[float]) -> float :
    total = 0.0
    for v in values :
        total += v
    return total

def my_mean(values : List[float]) -> float :
    n = my_count(values)
    if n == 0 :
        return float("nan")
    return my_sum(values) / n

def my_std(values : List[float]) -> float :
    var = my_var(values)
    if var != var :
        return float("nan")
    return var ** 0.5

def my_min(sorted_vals : List[float]) -> float :
    if my_count(sorted_vals) == 0 :
        return float("nan")
    return sorted_vals[0]

def my_max(sorted_vals : List[float]) -> float :
    n = int(my_count(sorted_vals))
    if n == 0 :
        return float("nan")
    return sorted_vals[n - 1]

def my_percentile(sorted_vals : List[float], p : float) -> float :
    n = int(my_count(sorted_vals))
    if n == 0 :
        return float("nan")
    if n == 1 :
        return sorted_vals[0]

    # Linear interpolation between closest ranks
    pos = (p / 100.0) * (n - 1)
    low = int(pos)
    high = low + 1 if low + 1 < n else low
    weight = pos - low
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * weight

def my_var(values : List[float]) -> float :
    n = my_count(values)
    if n <= 1 :
        return float("nan")
    mean = my_mean(values)
    squared_diffs = 0.0
    for v in values :
        diff = v - mean
        squared_diffs += diff * diff
    # Sample variance (Bessel's correction: N - 1)
    return squared_diffs / (n - 1)

def compute_stats(numeric_data : Dict[str, List]) -> Dict[str, Dict[str, float]] :
    stats : Dict[str, Dict[str, float]] = {}

    for col, raw_values in numeric_data.items() :
        clean_values = utils.drop_none(raw_values)
        sorted_vals = sorted(clean_values)
        q1 = my_percentile(sorted_vals, 25.0)
        q3 = my_percentile(sorted_vals, 75.0)
        min_val = my_min(sorted_vals)
        max_val = my_max(sorted_vals)

        stats[col] = {
            "Count" : my_count(clean_values),
            "Mean"  : my_mean(clean_values),
            "Std"   : my_std(clean_values),
            "Min"   : my_min(sorted_vals),
            "25%"   : my_percentile(sorted_vals, 25.0),
            "50%"   : my_percentile(sorted_vals, 50.0),
            "75%"   : my_percentile(sorted_vals, 75.0),
            "Max"   : my_max(sorted_vals),
            # Bonus values
            "Var"     : my_var(clean_values),
            "Range"   : max_val - min_val,
            "IQR"     : q3 - q1,
        }

    return stats

def print_table(stats : Dict[str, Dict[str, float]]) -> None :
    if not stats :
        print(f"{colors.Yellow}Warning : No numeric columns found{colors.Reset}")
        return

    metrics = ["Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max", "Var", "Range", "IQR"]
    columns = list(stats.keys())

    # Column display settings
    label_width = 8
    min_col_width = 16
    max_name_len = 16  # Truncate header names longer than this

    # Compute display names and widths without relying on len()
    display_names : Dict[str, str] = {}
    col_widths : Dict[str, int] = {}
    for col in columns :
        name_len = 0
        for _ in col :
            name_len += 1

        if name_len > max_name_len :
            display_names[col] = col[:max_name_len - 3] + "..."
            padded_len = max_name_len + 2
        else :
            display_names[col] = col
            padded_len = name_len + 2

        col_widths[col] = padded_len if padded_len > min_col_width else min_col_width

    # Split columns into chunks that fit inside the current terminal width
    term_width = shutil.get_terminal_size(fallback=(120, 24)).columns
    chunks : List[List[str]] = []
    current_chunk : List[str] = []
    current_width = label_width

    for col in columns :
        w = col_widths[col]
        if current_chunk and current_width + w > term_width :
            chunks.append(current_chunk)
            current_chunk = [col]
            current_width = label_width + w
        else :
            current_chunk.append(col)
            current_width += w

    if current_chunk :
        chunks.append(current_chunk)

    # Print each block cleanly
    for i, chunk in enumerate(chunks) :
        if i > 0 :
            print()  # Blank line between blocks

        # Header row
        header_line = " " * label_width
        for col in chunk :
            padded_name = f"{display_names[col]:>{col_widths[col]}}"
            header_line += f"{colors.Bold}{colors.BrightGreen}{padded_name}{colors.Reset}"
        print(header_line)

        # Metric rows
        for metric in metrics :
            padded_label = f"{metric:<{label_width}}"
            row_line = f"{colors.Bold}{colors.Purple}{padded_label}{colors.Reset}"

            for col in chunk :
                val = stats[col][metric]
                padded_val = f"{val:>{col_widths[col]}.6f}"
                if val != val :
                    row_line += f"{colors.BrightBlack}{padded_val}{colors.Reset}"
                else :
                    row_line += padded_val
            print(row_line)

def main() -> None :
    if len(sys.argv) != 2 :
        print(
            f"{colors.Red}{colors.Deny} Error wrong args \n"
            f"{colors.Yellow}Try : python3 -m Data_Visualization.describe <dataset.csv>{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    filepath = sys.argv[1]
    try :
        headers, rows = utils.load_csv(filepath)
    except FileNotFoundError :
        print(
            f"{colors.Red}{colors.Deny} Error : file {colors.Cyan}'{filepath}'{colors.Red} not found{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as err :
        print(
            f"{colors.Red}{colors.Deny} Error reading {colors.Cyan}'{filepath}'{colors.Reset} : {colors.Red}{err}{colors.Reset}",
            file=sys.stderr,
        )
        sys.exit(1)

    numeric_data = utils.get_numeric_columns(headers, rows)
    stats = compute_stats(numeric_data)
    print_table(stats)

if __name__ == "__main__" :
    main()
