import csv

# Name of the CSV file to read
csv_file = "anomaly_scores_unbalanced.csv"

target_name = "srsT_nlos_ru3_181224.raw"
valori = []

with open(csv_file, "r", newline="") as f:
    reader = csv.reader(f)
    for row in reader:
        # row = [filename, label, value]
        if len(row) != 3:
            continue  # skip malformed rows

        filename, label, valore_str = row

        if filename == target_name:
            try:
                valore = float(valore_str)
                valori.append(valore)
            except ValueError:
                pass  # ignore non-convertible values

if valori:
    media = sum(valori) / len(valori)
    print(f"Totali valori trovati per {target_name}: {len(valori)}")
    print(f"Media dei valori per {target_name}: {media}")
else:
    print("Nessun valore trovato per il target specificato.")
