import csv
import os

file_name = "behavior_data.csv"

# create file + header if not exists
if not os.path.exists(file_name):
    with open(file_name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "eye_ratio",
            "blink_rate",
            "face_ratio",
            "head_movement",
            "label"
        ])

print("CSV file ready:", file_name)
