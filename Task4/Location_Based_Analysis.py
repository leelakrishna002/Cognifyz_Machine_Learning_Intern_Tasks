# ===================== Imports =====================
import os
import sys
from datetime import datetime

import pandas as pd
import pyfiglet
import matplotlib.pyplot as plt

# ===================== Banner ======================
print(pyfiglet.figlet_format("ML - Picasso"))
print("Task 4 - Location Based Analysis\n")

try:
    # ===================== Load Dataset =====================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(BASE_DIR, "Dataset.csv")

    data = pd.read_csv(csv_path)
    data.dropna(inplace=True)

    print("[*] Dataset loaded successfully")
    print("[*] Total records:", len(data), "\n")

    # ===================== Geographic Distribution =====================
    plt.figure(figsize=(10, 6))
    plt.scatter(
        data['Longitude'],
        data['Latitude'],
        alpha=0.4
    )
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Geographical Distribution of Restaurants")
    plt.tight_layout()
    plt.show()

    # ===================== Restaurants per Locality =====================
    locality_count = data['Locality'].value_counts().head(10)

    plt.figure(figsize=(10, 6))
    locality_count.plot(kind='bar')
    plt.xlabel("Locality")
    plt.ylabel("Number of Restaurants")
    plt.title("Top 10 Localities by Restaurant Count")
    plt.tight_layout()
    plt.show()

    # ===================== Average Rating by Locality =====================
    avg_rating = (
        data.groupby('Locality')['Aggregate rating']
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    plt.figure(figsize=(10, 6))
    avg_rating.plot(kind='bar')
    plt.xlabel("Locality")
    plt.ylabel("Average Rating")
    plt.title("Top 10 Localities by Average Rating")
    plt.tight_layout()
    plt.show()

    # ===================== Average Cost by Locality =====================
    avg_cost = (
        data.groupby('Locality')['Average Cost for two']
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    plt.figure(figsize=(10, 6))
    avg_cost.plot(kind='bar')
    plt.xlabel("Locality")
    plt.ylabel("Average Cost for Two")
    plt.title("Top 10 Costliest Localities")
    plt.tight_layout()
    plt.show()

    # ===================== Insights =====================
    print("[*] Key Insights:")
    print("- Restaurants are densely concentrated in a few localities.")
    print("- High restaurant density does not always imply higher ratings.")
    print("- Premium localities tend to have higher average costs.")
    print("- Certain areas consistently attract highly rated restaurants.")

except Exception as e:
    print("[-] Error:", e)
    print(
        "[-] Exited at:",
        datetime.now().strftime("%I:%M %p, %d %B %Y")
    )
    sys.exit()
