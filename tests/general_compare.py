from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score

import os
import pandas as pd

import time

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src import NaiveBayes


script_dir = os.path.dirname(os.path.abspath(__file__))

csv_path = os.path.join(script_dir, 'labeled.csv')

data = pd.read_csv(csv_path)


# cl = NaiveBayes.PandasNaiveBayes()
# cl.fit(data['comment'],data['toxic'])

# my_msg = pd.Series(['Извините, что так получилось. '])
# print(cl.getProba(my_msg))


tests = [('Из sklearn',Pipeline([
    ("bow", CountVectorizer(
        lowercase=False,
        token_pattern=r"[^!?,|;.\s|]+"
    )),
    ("nb", MultinomialNB(alpha=1)),
])), ('Разрабатываемый',NaiveBayes.PandasNaiveBayes())]


amount_of_tests = 10

for label,clf in tests:

    average_train_time, average_pred_time, average_accuracy = 0, 0, 0

    for iteration in range(amount_of_tests):
        X_train, X_test,y_train, y_test = train_test_split(data['comment'],data['toxic'],random_state=iteration,train_size=0.6)
        
        start_time = time.perf_counter()
        clf.fit(X_train,y_train)
        end_time = time.perf_counter()

        average_train_time += end_time - start_time

        start_time = time.perf_counter()
        res = clf.predict(X_test)
        end_time = time.perf_counter()

        average_pred_time += end_time - start_time

        average_accuracy  += accuracy_score(y_test,res)


    print("\n------------------")
    print(label)
    print(f"Время обучения: {average_train_time/amount_of_tests:.4f} seconds")
    print(f"Время инференса: {average_pred_time/amount_of_tests:.4f} seconds")
    print(f"Accuracy {average_accuracy/amount_of_tests}")