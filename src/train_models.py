import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib


def get_models_dir():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(script_dir, os.pardir))
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    return models_dir


def main():
    models_dir = get_models_dir()
    X_path = os.path.join(models_dir, 'X.npy')
    y_path = os.path.join(models_dir, 'y.npy')

    if not (os.path.exists(X_path) and os.path.exists(y_path)):
        raise FileNotFoundError(f'Expected files missing in {models_dir}: X.npy and y.npy')

    X = np.load(X_path)
    y = np.load(y_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))>1 else None
    )

    svm = SVC(random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)

    svm.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    y_pred_svm = svm.predict(X_test)
    y_pred_rf = rf.predict(X_test)

    acc_svm = accuracy_score(y_test, y_pred_svm)
    acc_rf = accuracy_score(y_test, y_pred_rf)

    print(f'SVM accuracy: {acc_svm:.4f}')
    print(f'Random Forest accuracy: {acc_rf:.4f}')

    if acc_svm >= acc_rf:
        best = svm
        best_name = 'svm'
        best_score = acc_svm
    else:
        best = rf
        best_name = 'random_forest'
        best_score = acc_rf

    best_path = os.path.join(models_dir, 'best_model.joblib')
    joblib.dump(best, best_path)
    print(f'Saved best model ({best_name}, accuracy={best_score:.4f}) to {best_path}')


if __name__ == '__main__':
    main()
