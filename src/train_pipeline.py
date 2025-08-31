import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import tempfile
import shutil
import glob
import requests
from urllib.parse import urlparse

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score


def load_data(path):
    """Load a CSV from a local path, a direct HTTP(S) CSV link, or a Kaggle dataset page URL.

    For Kaggle dataset URLs this function uses the Kaggle API (python package `kaggle`) and
    requires that the user has configured Kaggle credentials (KAGGLE_USERNAME and KAGGLE_KEY
    or via `kaggle` CLI). If the kaggle package is not available or authentication fails an
    informative error is raised.
    """
    # Handle HTTP(S) links
    if isinstance(path, str) and path.startswith(('http://', 'https://')):
        # Kaggle dataset page URL (e.g. https://www.kaggle.com/datasets/yasserh/titanic-dataset)
        if 'kaggle.com' in path:
            parsed = urlparse(path)
            parts = parsed.path.split('/')
            try:
                idx = parts.index('datasets')
                slug = '/'.join(parts[idx + 1: idx + 3])
            except ValueError:
                raise ValueError("Could not parse Kaggle dataset slug from URL. Use a URL like https://www.kaggle.com/datasets/<owner>/<dataset>")

            tmpdir = tempfile.mkdtemp()
            try:
                try:
                    from kaggle.api.kaggle_api_extended import KaggleApi
                except Exception as e:
                    raise RuntimeError("Kaggle package not installed. Install it with 'pip install kaggle' and configure your credentials (KAGGLE_USERNAME/KAGGLE_KEY).") from e

                api = KaggleApi()
                api.authenticate()
                api.dataset_download_files(slug, path=tmpdir, unzip=True)

                # find the first CSV in the downloaded files
                csvs = glob.glob(os.path.join(tmpdir, '*.csv'))
                if not csvs:
                    csvs = glob.glob(os.path.join(tmpdir, '**', '*.csv'), recursive=True)
                if not csvs:
                    raise FileNotFoundError('No CSV file found in the downloaded Kaggle dataset.')
                csv_path = csvs[0]
                df = pd.read_csv(csv_path)
                return df
            finally:
                shutil.rmtree(tmpdir)
        else:
            # Direct CSV link: download and read
            resp = requests.get(path)
            resp.raise_for_status()
            tf = tempfile.NamedTemporaryFile(suffix='.csv', delete=False)
            try:
                tf.write(resp.content)
                tf.flush()
                tf.close()
                df = pd.read_csv(tf.name)
                return df
            finally:
                try:
                    os.unlink(tf.name)
                except Exception:
                    pass

    # Local file path
    return pd.read_csv(path)


def build_pipeline(numeric_features, categorical_features):
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42))
    ])

    return clf


def prepare_features(df):
    # Basic feature engineering similar to typical Titanic workflows
    df = df.copy()

    # Fill/transform some columns
    # Create Title from Name
    df['Title'] = df['Name'].str.extract(r',\s*([^\.]+)\.')
    df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    rare_titles = df['Title'].value_counts()[df['Title'].value_counts() < 10].index
    df['Title'] = df['Title'].replace(rare_titles, 'Rare')

    # Family size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    # Drop columns that won't be used directly
    df = df.drop(columns=['PassengerId', 'Ticket', 'Cabin', 'Name'])

    return df


def main(args):
    df = load_data(args.data_path)
    df = prepare_features(df)

    # Target and features
    y = df['Survived']
    X = df.drop(columns=['Survived'])

    # Identify numeric and categorical
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

    print('Numeric features:', numeric_features)
    print('Categorical features:', categorical_features)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipeline = build_pipeline(numeric_features, categorical_features)

    param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [None, 5, 10]
    }

    grid = GridSearchCV(pipeline, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    print('Best params:', grid.best_params_)
    print('Best CV score:', grid.best_score_)

    best_model = grid.best_estimator_

    # Evaluate on test set
    y_pred = best_model.predict(X_test)
    print('\nTest Accuracy:', accuracy_score(y_test, y_pred))
    print('\nClassification Report:\n', classification_report(y_test, y_pred))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print('\nConfusion Matrix:\n', cm)

    # ROC AUC if possible
    try:
        y_proba = best_model.predict_proba(X_test)[:, 1]
        print('\nROC AUC:', roc_auc_score(y_test, y_proba))
    except Exception:
        pass

    # Save pipeline
    joblib.dump(best_model, args.output)
    print(f'Pipeline saved to {args.output}')

    # Save metrics to output/metrics.txt
    out_dir = os.path.dirname(os.path.abspath(args.output)) or '.'
    os.makedirs(os.path.join(out_dir, 'output'), exist_ok=True)
    metrics_path = os.path.join(out_dir, 'output', 'metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write(f"Dataset URL: {args.data_path}\n")
        f.write(f"Numeric features: {numeric_features}\n")
        f.write(f"Categorical features: {categorical_features}\n")
        f.write(f"Best params: {grid.best_params_}\n")
        f.write(f"Best CV score: {grid.best_score_}\n")
        f.write(f"Test Accuracy: {accuracy_score(y_test, y_pred)}\n")
        f.write(f"Confusion Matrix: {cm.tolist()}\n")
        try:
            f.write(f"ROC AUC: {roc_auc_score(y_test, y_proba)}\n")
        except Exception:
            pass
    print(f'Metrics written to {metrics_path}')

    # Save ROC curve plot
    try:
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic')
        plt.legend(loc='lower right')
        roc_path = os.path.join(out_dir, 'output', 'roc_curve.png')
        plt.tight_layout()
        plt.savefig(roc_path)
        plt.close()
        print(f'ROC curve saved to {roc_path}')
    except Exception:
        pass

    # Save feature importances
    try:
        # Attempt to reconstruct feature names after preprocessing
        preprocessor = best_model.named_steps['preprocessor']
        # numeric features are known
        num_names = numeric_features
        # get categorical feature names from OneHotEncoder
        cat_names = []
        for name, trans, cols in preprocessor.transformers_:
            if name == 'cat':
                # 'trans' may be a Pipeline
                if hasattr(trans, 'named_steps') and 'onehot' in trans.named_steps:
                    ohe = trans.named_steps['onehot']
                elif isinstance(trans, type) and hasattr(trans, 'get_feature_names_out'):
                    ohe = trans
                else:
                    ohe = None
                if ohe is not None:
                    try:
                        cat_names = list(ohe.get_feature_names_out(categorical_features))
                    except Exception:
                        # fallback
                        cat_names = [f for f in categorical_features]
        feature_names = list(num_names) + list(cat_names)
        importances = best_model.named_steps['classifier'].feature_importances_
        if len(importances) == len(feature_names):
            # plot top features
            idx = np.argsort(importances)[::-1]
            top_n = min(20, len(importances))
            plt.figure(figsize=(8, max(4, top_n * 0.25)))
            plt.barh([feature_names[i] for i in idx[:top_n]][::-1], importances[idx[:top_n]][::-1])
            plt.xlabel('Feature importance')
            plt.title('Top feature importances')
            fi_path = os.path.join(out_dir, 'output', 'feature_importances.png')
            plt.tight_layout()
            plt.savefig(fi_path)
            plt.close()
            print(f'Feature importances saved to {fi_path}')
    except Exception:
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, default='Titanic-Dataset.csv')
    parser.add_argument('--output', type=str, default='model_pipeline.joblib')
    args = parser.parse_args()
    main(args)
