import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

import dagshub
dagshub.init(repo_owner='rijulml', repo_name='MLOPS-Experiments-with-MLflow', mlflow=True)

mlflow.set_tracking_uri('https://dagshub.com/rijulml/MLOPS-Experiments-with-MLflow.mlflow')


wine = load_wine()
X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

max_depth = 10
n_estimators = 10

# experiment_id = mlflow.create_experiment('MLFLOW-EXP1')

# experiment = mlflow.get_experiment(experiment_id)

# mlflow.set_experiment(experiment.name)

# mlflow.set_tracking_uri('http://localhost:5000')
mlflow.set_experiment('MLFLOW-EXP1')

with mlflow.start_run():
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_params({'max_depth':max_depth,'n_estimators':n_estimators})

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,6))

    sns.heatmap(cm, annot=True, cmap='Blues', fmt='d', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')

    plt.title('Confusion Matrix')

    plt.savefig('Confusion-matrix.png')

    mlflow.log_artifact("Confusion-matrix.png")
    mlflow.log_artifact(__file__)

    mlflow.set_tags({"Author":"Rijul", "Project":"Wine Classification Problem"})
    # mlflow.sklearn.load_model(rf, 'Random-Forest-Model')
    mlflow.sklearn.log_model(rf, 'Random-Forest-Model-1')


    print(accuracy)
