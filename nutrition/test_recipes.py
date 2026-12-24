import pandas as pd
import pytest
from recipes import find_columns, prepare_data, recommend, split


def test_query():
    names = ['apple', 'milk/cream', 'jam or jelly']
    assert find_columns(names, [' Apple ', 'apple', 'milk', 'cream', 'jelly']) == names
    with pytest.raises(ValueError):
        find_columns(names, ['unknown'])
    with pytest.raises(ValueError):
        find_columns(names, [])


def test_ranking():
    df = pd.DataFrame({'title': ['x', 'y', 'x', 'z', 'w', 'a'], 'rating': [3, 5, 4, 3, 4, 5]})
    features = pd.DataFrame({'apple': [1, 1, 1, 1, 1, 0], 'milk': [1, 0, 1, 0, 0, 0]})
    result = recommend(df, features, ['milk', 'apple'])
    assert result.title.tolist() == ['x', 'y', 'w']
    assert result.matches.tolist() == [2, 1, 1]
    assert result.rating.tolist() == [4, 5, 4]


def test_labels():
    df = pd.DataFrame({'title': ['x', ' X ', 'y', 'z'], 'rating': [1, 1, 3, 5]})
    x, y, titles = prepare_data(df, pd.DataFrame({'apple': [1, 1, 0, 0]}))
    assert y.tolist() == ['bad', 'so-so', 'great']
    assert titles.tolist() == ['x', 'y', 'z']
    assert list(x.columns) == ['apple']


def test_groups():
    titles = pd.Series(list('abcdefghijklmnop') * 2)
    train, valid, test = [set(titles.iloc[ids]) for ids in split(titles)]
    assert not train & valid
    assert not train & test
    assert not valid & test
    assert train | valid | test == set(titles)


def test_weight_order():
    from recipes import predict
    import numpy as np

    class model:
        classes_ = np.array(['bad', 'great', 'so-so'])

        def predict_proba(self, x):
            return np.array([[0.05, 0.80, 0.15]])

    assert predict(model(), [[1]], [2, 1, 8])[0] == 'so-so'
