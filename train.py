"""Train one model per action and compare ranking against a popularity baseline."""
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import ACTIONS, make_data


def precision_at_k(scores, truth, k):
    top = np.argsort(-scores, axis=1)[:, :k]
    return np.take_along_axis(truth, top, axis=1).mean()


def main():
    X, y = make_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {a: make_pipeline(StandardScaler(), LogisticRegression()).fit(X_tr, y_tr[a])
              for a in ACTIONS}
    pred = np.column_stack([models[a].predict_proba(X_te)[:, 1] for a in ACTIONS])
    popular = np.tile(y_tr.mean().values, (len(X_te), 1))
    for k in (1, 2):
        print(f"precision@{k}: model={precision_at_k(pred, y_te.values, k):.3f} "
              f"baseline={precision_at_k(popular, y_te.values, k):.3f}")
    joblib.dump(models, "model.joblib")
    print("saved model.joblib")


if __name__ == "__main__":
    main()
