from scipy.io import arff
import pandas as pd


def load_arff(filepath):
    # Load ARFF
    data, meta = arff.loadarff(filepath)
    df = pd.DataFrame(data)

    # 🔧 Fix byte strings → normal strings (robust to pandas versions)
    df = df.apply(lambda col: col.map(lambda x: x.decode() if isinstance(x, bytes) else x) if col.dtype == object else col)

    # 🏷 Rename label column
    if 'class' in df.columns:
        df.rename(columns={'class': 'label'}, inplace=True)

    # 🎯 Convert label → binary
    # normal = 0, attack = 1
    if 'label' in df.columns:
        df['label'] = df['label'].apply(lambda x: 0 if str(x).strip().lower() == 'normal' else 1)

    # 🧹 Basic cleaning
    df.fillna(0, inplace=True)
    df.drop_duplicates(inplace=True)

    print(f"✅ ARFF loaded successfully from {filepath}!")
    print("Shape:", df.shape)

    return df