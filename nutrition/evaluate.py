from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

from recipes import fit_model, predict, prepare_data, read_recipes, split


def evaluate():
    df, features = read_recipes()
    x, y, titles = prepare_data(df, features)
    train, valid, test = split(titles)
    print('train, valid, test:', len(train), len(valid), len(test))
    dummy = DummyClassifier(strategy='most_frequent')
    dummy.fit(x.iloc[train], y.iloc[train])
    model, weights = fit_model(x, y, train, valid)
    print('веса по валидации:', dict(zip(model.classes_.tolist(), weights)))
    xt, yt = x.iloc[test], y.iloc[test]
    pred = predict(model, xt, weights)
    results = {'частый класс': dummy.predict(xt), 'ансамбль': model.predict(xt), 'с весами': pred}
    for name, labels in results.items():
        score = f1_score(yt, labels, average='macro')
        print(f'{name}: accuracy {accuracy_score(yt, labels):.4f}, macro f1 {score:.4f}')
        print(classification_report(yt, labels, digits=4, zero_division=0))


if __name__ == '__main__':
    evaluate()
