import pandas as pd

def load_data():
    df = pd.read_csv('/kaggle/input/datasets/redwankarimsony/heart-disease-data/heart_disease_uci.csv')
    return df

if __name__ == "__main__":
    df = load_data()
    print("Dataset loaded successfully")
    print("Shape:", df.shape)
