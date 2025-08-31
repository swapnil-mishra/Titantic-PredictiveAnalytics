import os
import tempfile
import pandas as pd
import joblib
import sys
import pathlib

# ensure src/ is on sys.path for imports during tests
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from train_pipeline import prepare_features, build_pipeline, load_data


def test_prepare_features_basic():
    # create a minimal DataFrame similar to titanic
    df = pd.DataFrame({
        'PassengerId': [1, 2],
        'Survived': [0, 1],
        'Pclass': [3, 1],
        'Name': ['Braund, Mr. Owen Harris', 'Cumings, Mrs. John Bradley (Florence Briggs Thayer)'],
        'Sex': ['male', 'female'],
        'Age': [22, 38],
        'SibSp': [1, 1],
        'Parch': [0, 0],
        'Ticket': ['A/5 21171', 'PC 17599'],
        'Fare': [7.25, 71.2833],
        'Cabin': [None, 'C85'],
        'Embarked': ['S', 'C']
    })
    out = prepare_features(df)
    assert 'Title' in out.columns
    assert 'FamilySize' in out.columns
    assert 'Name' not in out.columns


def test_pipeline_fit(tmp_path):
    # small dataset saved to CSV and loaded via load_data
    df = pd.DataFrame({
        'PassengerId': [1, 2, 3, 4],
        'Survived': [0, 1, 0, 1],
        'Pclass': [3, 1, 3, 2],
        'Name': ['A, Mr. X', 'B, Mrs. Y', 'C, Miss Z', 'D, Mr. W'],
        'Sex': ['male', 'female', 'female', 'male'],
        'Age': [22, 38, 26, 35],
        'SibSp': [1, 1, 0, 0],
        'Parch': [0, 0, 0, 0],
        'Ticket': ['1', '2', '3', '4'],
        'Fare': [7.25, 71.28, 8.05, 10.5],
        'Cabin': [None, None, None, None],
        'Embarked': ['S', 'C', 'S', 'Q']
    })
    csv_path = tmp_path / 'mini.csv'
    df.to_csv(csv_path, index=False)

    loaded = load_data(str(csv_path))
    processed = prepare_features(loaded)
    y = processed['Survived']
    X = processed.drop(columns=['Survived'])

    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

    pipe = build_pipeline(numeric_features, categorical_features)
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert len(preds) == len(y)


def test_model_save_load(tmp_path):
    df = pd.DataFrame({
        'PassengerId': [1, 2],
        'Survived': [0, 1],
        'Pclass': [3, 1],
        'Name': ['A, Mr. X', 'B, Mrs. Y'],
        'Sex': ['male', 'female'],
        'Age': [22, 38],
        'SibSp': [1, 1],
        'Parch': [0, 0],
        'Ticket': ['1', '2'],
        'Fare': [7.25, 71.28],
        'Cabin': [None, None],
        'Embarked': ['S', 'C']
    })
    processed = prepare_features(df)
    y = processed['Survived']
    X = processed.drop(columns=['Survived'])
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    pipe = build_pipeline(numeric_features, categorical_features)
    pipe.fit(X, y)

    model_path = tmp_path / 'model.joblib'
    joblib.dump(pipe, model_path)
    loaded = joblib.load(model_path)
    assert hasattr(loaded, 'predict')
