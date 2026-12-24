import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

folder = Path(__file__).resolve().parent


def read_recipes():
    names = (folder / 'ingredients.txt').read_text(encoding='utf-8').splitlines()
    df = pd.read_csv(folder / 'data/epi_r.csv', usecols=['title', 'rating'] + names)
    df = df.dropna(subset=['title', 'rating']).copy()
    df['title'] = df.title.str.strip()
    df[names] = df[names].fillna(0).astype('int8')
    return df, df[names]


def ingredient_map(names):
    columns = {name: name for name in names}
    for name in names:
        for part in name.replace(' or ', '/').split('/'):
            columns.setdefault(part.strip(), name)
    return columns


def find_columns(names, products):
    aliases = ingredient_map(names)
    items = [item.strip().lower() for item in products if item.strip()]
    if not items:
        raise ValueError('укажи хотя бы один ингредиент')
    unknown = sorted(set(items) - aliases.keys())
    if unknown:
        raise ValueError('нет в списке: ' + ', '.join(unknown))
    return list(dict.fromkeys(aliases[item] for item in items))


def recommend(df, features, products):
    columns = find_columns(features.columns, products)
    matches = df[['title', 'rating']].copy()
    matches['matches'] = features[columns].sum(axis=1)
    matches = matches[matches.matches > 0]
    matches = matches.sort_values(['matches', 'rating', 'title'], ascending=[False, False, True])
    return matches.drop_duplicates('title').head(3)


def prepare_data(df, features):
    titles = df.title.str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
    data = features.assign(title=titles, rating=df.rating).drop_duplicates()
    labels = pd.cut(data.rating, [-1, 1, 3, 5], labels=['bad', 'so-so', 'great'])
    return data[features.columns], labels, data.title


def make_model():
    lr = LogisticRegression(max_iter=500, random_state=21)
    rf = RandomForestClassifier(n_estimators=50, random_state=21)
    return VotingClassifier([('lr', lr), ('rf', rf)], voting='soft')


def split(titles):
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=21)
    rest, test = next(outer.split(titles, groups=titles))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=21)
    train, valid = next(inner.split(rest, groups=titles.iloc[rest]))
    return rest[train], rest[valid], test


def choose_weights(model, x, y):
    probs = model.predict_proba(x)
    best = -1
    for low in [1, 2, 3, 4, 6, 8, 12]:
        for middle in [1, 2, 4, 6, 8, 12, 16, 24]:
            by_class = {'bad': low, 'so-so': middle, 'great': 1}
            weights = [by_class[label] for label in model.classes_]
            pred = model.classes_[(probs * weights).argmax(axis=1)]
            score = f1_score(y, pred, average='macro')
            if score > best:
                best = score
                chosen = weights
    return chosen


def fit_model(x, y, train, valid):
    model = make_model()
    model.fit(x.iloc[train], y.iloc[train])
    weights = choose_weights(model, x.iloc[valid], y.iloc[valid])
    return model, weights


def predict(model, x, weights):
    scores = model.predict_proba(x) * weights
    return model.classes_[scores.argmax(axis=1)]


def run(products):
    df, features = read_recipes()
    matches = recommend(df, features, products)
    if matches.empty:
        print('нет совпадений')
        return
    print(matches.to_string(index=False))
    columns = find_columns(features.columns, products)
    row = pd.DataFrame(0, columns=features.columns, index=[0])
    row.loc[0, columns] = 1
    x, y, titles = prepare_data(df, features)
    train, valid, _ = split(titles)
    model, weights = fit_model(x, y, train, valid)
    print('прогноз категории для набора продуктов:', predict(model, row, weights)[0])


if __name__ == '__main__':
    try:
        run(sys.argv[1:] or ['apple', 'cinnamon'])
    except ValueError as error:
        sys.exit(str(error))
