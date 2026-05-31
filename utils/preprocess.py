import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_data(df, training=True, encoders=None, scaler=None):
    df = df.copy()

    labels = None
    if 'label' in df.columns:
        labels = df['label']
        df = df.drop('label', axis=1)

    # Encoding
    if training:
        encoders = {}
        for col in df.select_dtypes(include='object').columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le
    else:
        for col in encoders:
            df[col] = encoders[col].transform(df[col])

    # Scaling
    if training:
        scaler = StandardScaler()
        df = scaler.fit_transform(df)
    else:
        df = scaler.transform(df)

    return df, labels, encoders, scaler