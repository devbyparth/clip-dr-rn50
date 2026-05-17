import os
import csv


def ensure_csv_header(path, header):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)


def read_last_epoch(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    with open(path) as f:
        rows = [line.strip() for line in f if line.strip()]
    if len(rows) <= 1:
        return 0
    try:
        return int(float(rows[-1].split(",")[0]))
    except Exception:
        return 0

