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

max_depth = [None, 5, 10, 15, 20]
n_estimators = [10,20,50,100]
params = {'max_depth':max_depth, 'n_estimators':n_estimators}

# experiment_id = mlflow.create_experiment('MLFLOW-EXP1')

# experiment = mlflow.get_experiment(experiment_id)

# mlflow.set_experiment(experiment.name)

df_train = pd.DataFrame(X_train)
df_train['target'] = y_train

df_test = pd.DataFrame(X_test)
df_test['target'] = y_test

mlflow.set_tracking_uri('http://localhost:5000')
# mlflow.autolog()
mlflow.set_experiment('MLFLOW-EXP2')

rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)

gv = GridSearchCV(estimator= rf, param_grid=params, cv=5, verbose=2)

with mlflow.start_run() as parent:
    gv.fit(X_train, y_train)
    train_dataset = mlflow.data.from_pandas(df = df_train,targets= 'target', name="breast_cancer")
    test_dataset = mlflow.data.from_pandas(df=df_test, targets='target', name="breast_cancer")

    mlflow.log_inputs(datasets=[train_dataset, test_dataset], contexts=['training', 'testing'], tags_list=[{'split':'training', 'version':'v1'},
                                                                                                                {'split':'testing', 'version':'v1'}])
    y_pred = gv.best_estimator_.predict(X_test)
    

    for i in range(0,len(gv.cv_results_['params'])):

        with mlflow.start_run(nested=True) as child:

            accuracy = gv.cv_results_['mean_test_score'][i]
            best_params = gv.cv_results_['params'][i]

            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_param("best paramers", best_params)

    accuracy = accuracy_score(y_test, y_pred)
    best_params = gv.best_estimator_

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_param("best paramers", best_params)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,6))

    sns.heatmap(cm, annot=True, cmap='Blues', fmt='d', xticklabels=breast_cancer.target_names, yticklabels=breast_cancer.target_names)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')

    plt.title('Confusion Matrix')

    # plt.savefig('Confusion-matrix_bc.png')

    mlflow.log_artifact("Confusion-matrix.png")

    # mlflow.sklearn.load_model(rf, 'Random-Forest-Model')
    mlflow.sklearn.log_model(gv.best_estimator_, f'Random-Forest-Model')

    mlflow.log_artifact(__file__)

    mlflow.set_tags({"Author":"Rijul", "Project":"Wine Classification Problem"})
    print(accuracy)
