from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


class DataPreparations():
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        features = self.separate_group_of_ingridient(X)
        self.jam_or_jelly(features)
        return features
    
    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def separate_group_of_ingridient(self, X):
        features = X.copy()
        columns = features.columns
        for i, column in enumerate(columns):
            if('/' in column):
                products = column.split('/')
                for j, product in enumerate(products):
                    try:
                        features.insert(i+j, product, features[column])
                    except ValueError:
                        pass
                features.drop(column, axis=1, inplace=True)
        return features
    
    def jam_or_jelly(self, features):
        index = features.columns.get_loc('jam or jelly')
        features.insert(index, 'jam', features['jam or jelly'])
        features.insert(index+1, 'jelly', features['jam or jelly'])
        features.drop('jam or jelly', axis=1, inplace=True)


def recommend(df, features, products):
    unknown = set(products) - set(features.columns)
    if unknown or not products:
        raise ValueError(f"проверь список ингредиентов: {sorted(unknown)}")
    products = list(dict.fromkeys(products))
    matches = df[["title", "rating"]].copy()
    matches["matches"] = features[products].sum(axis=1)
    return (matches[matches["matches"] > 0]
            .sort_values(["matches", "rating"], ascending=False)
            .drop_duplicates("title").head(3))


def run(products):
    names = Path("ingredients.txt").read_text(encoding="utf-8").splitlines()
    df = pd.read_csv("data/epi_r.csv").dropna(subset=["rating"])
    features = DataPreparations().fit_transform(df[names].fillna(0))
    print(recommend(df, features, products))
    labels = pd.cut(df.rating, [-1, 1, 3, 5], labels=["bad", "so-so", "great"])
    X, _, y, _ = train_test_split(features, labels, stratify=labels, random_state=21)
    model = VotingClassifier([
        ("lr", LogisticRegression(max_iter=500)),
        ("rf", RandomForestClassifier(n_estimators=50, random_state=21))
    ], voting="soft")
    model.fit(X, y)
    row = pd.DataFrame(0, columns=features.columns, index=[0])
    row.loc[0, products] = 1
    print("категория рейтинга", model.predict(row)[0])


if __name__ == "__main__":
    import sys
    run([item.strip().lower() for item in sys.argv[1:]] or ["apple", "cinnamon"])
