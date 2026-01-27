import os
import pandas as pd


import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src import NaiveBayes


script_dir = os.path.dirname(os.path.abspath(__file__))

csv_path = os.path.join(script_dir, 'labeled.csv')

data = pd.read_csv(csv_path)

clf = NaiveBayes.PandasNaiveBayes()
clf.fit(data['comment'],data['toxic'])

print("Распознаватель готов!")

while True:
    msg = input()
    res = clf.predict(pd.Series([msg]))
    if res[0] == 1:
        print("Это оскорбительно\n")
    else:
        print("Приемлемое сообщение\n")
    