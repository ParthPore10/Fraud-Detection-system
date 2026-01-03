from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import roc_auc_score, average_precision_score

def base_model(seed: int = 42,
               n_estimators: int = 5000,          
               learning_rate: float = 0.05,
               num_leaves: int = 64,
               subsample: float = 0.9,
               colsample_bytree: float = 0.9,
               n_jobs: int = -1,
               force_row_wise: bool = True):
    return LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=seed,
        n_jobs=n_jobs,
        force_row_wise=force_row_wise, 
    )

def evaluate_model(model, X, y):
    best_it = getattr(model, "best_iteration_", None)
    if best_it is not None and best_it > 0:
        proba = model.predict_proba(X, num_iteration=best_it)[:, 1]
    else:
        proba = model.predict_proba(X)[:, 1]

    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "best_iteration": int(best_it) if best_it is not None else None,
    }, proba

def train_and_evaluate(x_trans_train, y_train, x_trans_val, y_val,
                       early_stop_rounds: int = 200, **model_kwargs):
    model = base_model(**model_kwargs)

    model.fit(
        x_trans_train, y_train,
        eval_set=[(x_trans_val, y_val)],
        eval_metric="auc",
        callbacks=[
            early_stopping(stopping_rounds=early_stop_rounds, first_metric_only=True),
            log_evaluation(period=50),
        ],
    )

    metrics, pred_val = evaluate_model(model, x_trans_val, y_val)
    return model, pred_val, metrics


if __name__ == "__main__":
    from src.data.load_data import load_data
    from src.data.split import split_data
    from src.features.preprocess import preproccesing, fit_col_transform

    train_tx = r"/Users/parthpore/Documents/ML/Fraud Risk/src/data/dataset/train_transaction.csv"
    train_id = r"/Users/parthpore/Documents/ML/Fraud Risk/src/data/dataset/train_identity.csv"

    x, y, meta = load_data(train_tx, train_id)

    x_train, y_train, x_val, y_val, x_test, y_test = split_data(x, y)

    preprocessor = preproccesing(x_train)
    Xtr, Xva, Xte = fit_col_transform(preprocessor, x_train, x_val, x_test)

    model, pred_val, val_metrics = train_and_evaluate(Xtr, y_train, Xva, y_val)
    print("VAL:", val_metrics)

    test_metrics, _ = evaluate_model(model, Xte, y_test)
    print("TEST:", test_metrics)
