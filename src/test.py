import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV

import matplotlib.pyplot as plt
import seaborn as sns


breast_cancer = load_breast_cancer()
X = breast_cancer.data
y = breast_cancer.target


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

max_depth = [None, 5]
n_estimators = [10,20]
params = {'max_depth':max_depth, 'n_estimators':n_estimators}

# experiment_id = mlflow.create_experiment('MLFLOW-EXP1')

# experiment = mlflow.get_experiment(experiment_id)

# mlflow.set_experiment(experiment.name)

df_train = pd.DataFrame(X_train)
df_train['target'] = y_train

df_test = pd.DataFrame(X_test)
df_test['target'] = y_test

# mlflow.set_tracking_uri('http://localhost:5000')
# # mlflow.autolog()
# mlflow.set_experiment('MLFLOW-EXP2')
rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)

gv = GridSearchCV(estimator= rf, param_grid=params, cv=5, verbose=2)

with mlflow.start_run() as parent:
    gv.fit(X_train, y_train)

    
    gv = GridSearchCV(estimator= rf, param_grid=params, cv=5, verbose=2)
    gv.fit(X_train, y_train)
    print("#####################")
    print(gv.cv_results_)