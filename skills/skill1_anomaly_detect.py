import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def load_secom_data():
    df = pd.read_csv("data/secom.data", sep=' ', header=None)
    labels = pd.read_csv("data/secom_labels.data", sep=' ', header=None)
    labels.columns = ["label", "timestamp"]
    
    # 결측치 평균으로 채우기
    df = df.fillna(df.mean())
    return df, labels

def detect_anomaly(df):
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df)
    
    model = IsolationForest(contamination=0.05, random_state=42)
    preds = model.fit_predict(df_scaled)
    
    # -1이 이상, 1이 정상
    anomaly_indices = np.where(preds == -1)[0]
    
    print(f"전체 샘플 수: {len(df)}")
    print(f"이상 감지 수: {len(anomaly_indices)}")
    print(f"이상 인덱스 (앞 5개): {anomaly_indices[:5]}")
    
    return anomaly_indices, df

if __name__ == "__main__":
    df, labels = load_secom_data()
    anomaly_indices, df = detect_anomaly(df)