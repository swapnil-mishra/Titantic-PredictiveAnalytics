import sys
import pathlib
import os
import io
import pandas as pd
import pytest

# ensure src/ is on sys.path for imports during tests
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from train_pipeline import load_data, prepare_features, build_pipeline


def test_load_data_nonexistent_file_raises():
    with pytest.raises(FileNotFoundError):
        load_data('this_file_does_not_exist.csv')


def test_load_data_direct_csv_mock(monkeypatch, tmp_path):
    # create a small CSV content
    csv_content = 'A,B\n1,2\n3,4\n'

    class DummyResp:
        def __init__(self, content, status_code=200):
            self.content = content.encode('utf-8')
            self.status_code = status_code
        def raise_for_status(self):
            if self.status_code != 200:
                raise Exception('HTTP error')

    def fake_get(url):
        return DummyResp(csv_content)

    monkeypatch.setattr('requests.get', fake_get)

    df = load_data('https://example.com/data.csv')
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ['A', 'B']
    assert df.shape == (2, 2)


def test_load_data_kaggle_url_malformed_raises():
    # URL that doesn't contain the /datasets/ segment should raise ValueError
    with pytest.raises(ValueError):
        load_data('https://www.kaggle.com/username/dataset-page-without-datasets-segment')


def test_prepare_features_missing_columns_raises():
    # prepare_features expects columns like 'Name', 'SibSp', 'Parch'
    df = pd.DataFrame({'Survived': [0, 1]})
    with pytest.raises(KeyError):
        prepare_features(df)


def test_build_pipeline_returns_pipeline():
    pipe = build_pipeline([], [])
    from sklearn.pipeline import Pipeline
    assert isinstance(pipe, Pipeline)
    # should contain steps preprocessor and classifier
    assert 'preprocessor' in dict(pipe.steps)
    assert 'classifier' in dict(pipe.steps)
