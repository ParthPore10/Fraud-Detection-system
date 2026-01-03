import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer

def preproccesing(x_train:pd.DataFrame)->ColumnTransformer:

    if not isinstance(x_train,pd.DataFrame):
        raise TypeError("Provided data must be in pandas dataframe format")
   
    cat_col = x_train.select_dtypes(include=['object','category']).columns.to_list()
    num_cols = x_train.select_dtypes(exclude=['object','category']).columns.to_list()

    if len(set(cat_col).intersection(set(num_cols)))!=0:
        raise ValueError("Columns intersected")
    if len(cat_col)+len(num_cols) != x_train.shape[1]:
        raise ValueError('column length mismatched')
   
    numeric_steps = [("imputer",SimpleImputer(strategy="median"))]
   

    num_pipeline = Pipeline(steps=numeric_steps)

    cat_pipeline = Pipeline(steps=[
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("ord",OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))
    ])

    preprocesor = ColumnTransformer(
        transformers=[
            ("nums",num_pipeline,num_cols),
            ("cat",cat_pipeline,cat_col)
        ],
        remainder='drop'
    )

    return preprocesor

def fit_col_transform(preprocessor:ColumnTransformer,
                      x_train:pd.DataFrame,
                      x_val:pd.DataFrame,
                      x_test:pd.DataFrame):
    
    preprocessor.fit(x_train)

    x_trans_train = preprocessor.transform(x_train)
    x_trans_val = preprocessor.transform(x_val)
    x_trans_test = preprocessor.transform(x_test)

    return x_trans_train,x_trans_val,x_trans_test

if __name__ =="__main__":
    from src.data.load_data import load_data
    from src.data.split import split_data

    from src.data.load_data import load_data
    train_tx = r'/Users/parthpore/Documents/ML/Fraud Risk/src/data/dataset/train_transaction.csv'
    train_id =r'/Users/parthpore/Documents/ML/Fraud Risk/src/data/dataset/train_identity.csv'

    x,y,meta = load_data(train_tx,train_id)

    x_train, y_train, x_val, y_val, x_test, y_test= split_data(x,y)
    preprocesor = preproccesing(x_train)
    x_trans_train,x_trans_val,x_trans_test = fit_col_transform(preprocesor,
                                                               x_train,x_val,x_test)