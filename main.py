import pandas as pd
from preprocess import preprocess
from model_lr import train_lr
from model_rf import train_rf

def load_data():
    return pd.read_csv('/kaggle/input/datasets/redwankarimsony/heart-disease-data/heart_disease_uci.csv')

if __name__ == "__main__":
    df = load_data()
    X, y = preprocess(df)

    model_lr, acc_lr = train_lr(X, y)
    model_rf, acc_rf = train_rf(X, y)

    print("Logistic Accuracy:", acc_lr)
    print("Random Forest Accuracy:", acc_rf)

    if acc_rf > acc_lr:
        print("Selected Random Forest Model")
    else:
        print("Selected Logistic Regression Model")

    print("Workflow executed successfully by feature branch.")
