import pandas as pd

def preprocess(df):
    
    # Drop id column (not useful for ML)
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
    
    # Drop missing values
    df = df.dropna()

    # Convert target to binary
    df['num'] = df['num'].apply(lambda x: 1 if x > 0 else 0)

    # Separate features and target
    X = df.drop('num', axis=1)
    y = df['num']

    # One-hot encode categorical columns
    X = pd.get_dummies(X, drop_first=True)

    return X, y
