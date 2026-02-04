# ===================== Imports =====================
import os
import sys
from datetime import datetime

import pandas as pd
import pyfiglet

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ===================== Banner ======================
print(pyfiglet.figlet_format("Cuisine Classifier"))
print("Task 3 - Cuisine Classification\n")

try:
    # ===================== Load Dataset =====================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(BASE_DIR, "Dataset.csv")

    data = pd.read_csv(csv_path)
    data.dropna(inplace=True)

    print("[*] Dataset loaded successfully")
    print("[*] Total records (initial):", len(data))

    # ===================== Target Variable =====================
    data['Primary_Cuisine'] = data['Cuisines'].apply(
        lambda x: x.split(',')[0].strip()
    )

    # ===================== Keep Top 10 Cuisines =====================
    top_cuisines = data['Primary_Cuisine'].value_counts().nlargest(10).index
    data = data[data['Primary_Cuisine'].isin(top_cuisines)]

    print("[*] Records after cuisine filtering:", len(data))
    print("[*] Cuisine classes used:", list(top_cuisines), "\n")

    # ===================== Features & Target =====================
    X = data[['Locality', 'Average Cost for two', 'Votes']]
    y = data['Primary_Cuisine']

    X = pd.get_dummies(X)

    # ===================== Train-Test Split =====================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # ===================== Model =====================
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    # ===================== Prediction =====================
    y_pred = model.predict(X_test)

    # ===================== Evaluation =====================
    accuracy = accuracy_score(y_test, y_pred)

    print("[?] Accuracy:", round(accuracy, 2), "\n")
    print("[*] Classification Report:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

except Exception as e:
    print("[-] Error:", e)
    print(
        "[-] Exited at:",
        datetime.now().strftime("%I:%M %p, %d %B %Y")
    )
    sys.exit()
