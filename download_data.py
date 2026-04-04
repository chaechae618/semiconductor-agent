import urllib.request
import os

os.makedirs("data", exist_ok=True)

print("SECOM 데이터 다운로드 중...")
urllib.request.urlretrieve(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom.data",
    "data/secom.data"
)
urllib.request.urlretrieve(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom_labels.data",
    "data/secom_labels.data"
)
print("완료!")