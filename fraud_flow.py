import warnings
warnings.filterwarnings("ignore")

from metaflow import FlowSpec, current, Parameter, step
import mlflow

from src.data.load_data import load_data
from src.data.split import split_data
from src.features.preprocess import preproccesing, fit_col_transform
from src.model.train import train_and_evaluate, evaluate_model


class FraudDetection(FlowSpec):
    seed = Parameter("seed", default=42, type=int)
    test_size = Parameter("test_size", default=0.20, type=float)
    val_size = Parameter("val_size", default=0.20, type=float)

    n_estimators = Parameter("n_estimators", default=5000, type=int)
    learning_rate = Parameter("learning_rate", default=0.05, type=float)
    num_leaves = Parameter("num_leaves", default=64, type=int)
    subsample = Parameter("subsample", default=0.9, type=float)
    colsample_bytree = Parameter("colsample_bytree", default=0.9, type=float)
    n_jobs = Parameter("n_jobs", default=-1, type=int)

    early_stop_rounds = Parameter("early_stop_rounds", default=200, type=int)

    mlflow_tracking_uri = Parameter("mlflow_tracking_uri", default="file:./mlruns", type=str)
    mlflow_experiment = Parameter("mlflow_experiment", default="Fraud detection", type=str)

    train_tx = Parameter(
        "train_tx",
        default="/Users/parthpore/Documents/ML/Fraud Risk/src/data/dataset/train_transaction.csv",
        type=str,
    )
    train_id = Parameter(
        "train_id",
        default="/Users/parthpore/Documents/ML/Fraud Risk/src/data/dataset/train_identity.csv",
        type=str,
    )

    @step
    def start(self):
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        mlflow.set_experiment(self.mlflow_experiment)

        run = mlflow.start_run(run_name=f"{current.flow_name}-{current.run_id}")
        self.mlflow_run_id = run.info.run_id

        mlflow.set_tags({
            "metaflow_flow": current.flow_name,
            "metaflow_run_id": str(current.run_id),
        })

        mlflow.log_params({
            "seed": self.seed,
            "test_size": self.test_size,
            "val_size": self.val_size,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "n_jobs": self.n_jobs,
            "early_stop_rounds": self.early_stop_rounds,
            "train_tx": self.train_tx,
            "train_id": self.train_id,
        })

        mlflow.end_run()
        self.next(self.preprocess)

    @step
    def preprocess(self):
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        mlflow.start_run(run_id=self.mlflow_run_id)

        x, y, meta = load_data(self.train_tx, self.train_id)
        self.meta = meta

        x_train, y_train, x_val, y_val, x_test, y_test = split_data(
            x, y,
            test_size=self.test_size,
            val_size=self.val_size,
            seed=self.seed
        )

        preprocessor = preproccesing(x_train)
        Xtr, Xva, Xte = fit_col_transform(preprocessor, x_train, x_val, x_test)

        self.preprocessor = preprocessor
        self.Xtr, self.Xva, self.Xte = Xtr, Xva, Xte
        self.y_train, self.y_val, self.y_test = y_train, y_val, y_test

        mlflow.log_param("n_features_raw", int(x_train.shape[1]))
        mlflow.log_param("n_train", int(len(y_train)))
        mlflow.log_param("n_val", int(len(y_val)))
        mlflow.log_param("n_test", int(len(y_test)))

        mlflow.end_run()
        self.next(self.train)

    @step
    def train(self):
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        mlflow.start_run(run_id=self.mlflow_run_id)

        model, _, val_metrics = train_and_evaluate(
            self.Xtr, self.y_train,
            self.Xva, self.y_val,
            early_stop_rounds=self.early_stop_rounds,
            seed=self.seed,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            n_jobs=self.n_jobs,
        )

        self.model = model
        self.val_metrics = val_metrics


        self.test_metrics, _ = evaluate_model(self.model, self.Xte, self.y_test)

        mlflow.log_metrics({f"val_{k}": v for k, v in self.val_metrics.items() if v is not None})
        mlflow.log_metrics({f"test_{k}": v for k, v in self.test_metrics.items() if v is not None})


        best_it = getattr(self.model, "best_iteration_", None)
        if best_it is not None:
            mlflow.log_param("best_iteration", int(best_it))

        mlflow.end_run()
        self.next(self.end)

    @step
    def end(self):
        print("VAL:", self.val_metrics)
        print("TEST:", self.test_metrics)
        print("MLflow run_id:", self.mlflow_run_id)


if __name__ == "__main__":
    FraudDetection()