# ===================== Imports =====================
import os
import sys
from datetime import datetime

import pandas as pd
import pyfiglet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ===================== Banner ======================
print(pyfiglet.figlet_format("Restaurant Recommender"))
print("Task 2 - Content Based Recommendation\n")

try:
    # ===================== Load Dataset =====================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(BASE_DIR, "Dataset.csv")

    data = pd.read_csv(csv_path)
    data.dropna(inplace=True)

    print("[*] Dataset loaded successfully")
    print("[*] Total restaurants:", len(data), "\n")

    # ===================== Feature Selection =====================
    data['combined_features'] = (
        data['Cuisines'] + " " +
        data['Locality'] + " " +
        data['Average Cost for two'].astype(str)
    )

    # ===================== TF-IDF Vectorization =====================
    tfidf = TfidfVectorizer(stop_words='english')
    feature_matrix = tfidf.fit_transform(data['combined_features'])

    # ===================== Cosine Similarity =====================
    similarity_matrix = cosine_similarity(feature_matrix)

    # ===================== Recommendation Function =====================
    def recommend_restaurants(restaurant_name, top_n=5):
        if restaurant_name not in data['Restaurant Name'].values:
            print("[-] Restaurant not found in dataset")
            return

        index = data[data['Restaurant Name'] == restaurant_name].index[0]

        similarity_scores = list(enumerate(similarity_matrix[index]))
        similarity_scores = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )

        print(f"\nTop {top_n} recommendations for '{restaurant_name}':\n")

        for i in similarity_scores[1:top_n + 1]:
            print(
                "-",
                data.iloc[i[0]]['Restaurant Name'],
                "| Cuisine:",
                data.iloc[i[0]]['Cuisines'],
                "| Cost:",
                data.iloc[i[0]]['Average Cost for two']
            )

    # ===================== Sample Test =====================
    sample_restaurant = data['Restaurant Name'].iloc[0]
    recommend_restaurants(sample_restaurant)

except Exception as e:
    print("[-] Error:", e)
    print(
        "[-] Exited at:",
        datetime.now().strftime("%I:%M %p, %d %B %Y")
    )
    sys.exit()
