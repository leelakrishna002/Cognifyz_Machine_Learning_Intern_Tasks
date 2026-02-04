# ===================== Imports =====================
import os
import sys
from datetime import datetime

import pandas as pd
import pyfiglet
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ===================== Banner ======================
print(pyfiglet.figlet_format("Restaurant Rating Predictor"))
print("Version 1.1\n")

try:
    # ===================== Load Dataset =====================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(BASE_DIR, "Dataset.csv")

    data = pd.read_csv(csv_path)

    print("[*] Dataset shape before cleaning:", data.shape)

    # ===================== Handle Missing Values =====================
    data.dropna(inplace=True)

    print("[*] Dataset shape after cleaning:", data.shape, "\n")

    # ===================== Reduce High Cardinality =====================
    # Keep only top cuisines, rest as 'Other'
    top_cuisines = data['Cuisines'].value_counts().nlargest(10).index
    data['Cuisines'] = data['Cuisines'].apply(
        lambda x: x if x in top_cuisines else "Other"
    )

    # ===================== Feature Engineering =====================
    # Log transform votes to reduce dominance
    data['Votes'] = np.log1p(data['Votes'])

    X = data[['Locality', 'Cuisines', 'Average Cost for two', 'Votes']]
    y = data['Aggregate rating']

    # Encode categorical variables
    X = pd.get_dummies(X)

    # ===================== Train-Test Split =====================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ===================== Model Training =====================
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)

    # ===================== Prediction =====================
    y_pred = model.predict(X_test)

    # ===================== Evaluation =====================
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("[?] RMSE:", round(rmse, 4))
    print("[?] R2 Score:", round(r2, 2), "\n")

    # ===================== Feature Importance =====================
    feature_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    top_features = feature_df.head(10)

    print("[*] Top 10 Influential Features:\n")
    print(top_features, "\n")

    # ===================== Line Plot (Connected) =====================
    plt.figure(figsize=(10, 6))
    plt.plot(
        top_features['Importance'].values,
        top_features['Feature'].values,
        marker='o',
        linestyle='-'
    )
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.title("Top 10 Features Influencing Restaurant Ratings")
    plt.tight_layout()
    plt.show()

except Exception as e:
    print("[-] Error:", e)
    print(
        "[-] Exited at:",
        datetime.now().strftime("%I:%M %p, %d %B %Y")
    )
    sys.exit()
