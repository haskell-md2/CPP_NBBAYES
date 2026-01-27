import pandas as pd
import build._bayes_core as bc


class PandasNaiveBayes:
    def __init__(self,delimiters = None):
        if delimiters:
            self.model = bc.NaiveBayes(delimiters)
        else:
            self.model = bc.NaiveBayes()

    def fit(self, X, y):

        if isinstance(X, pd.DataFrame):
            X = X.astype(str).iloc[:, 0]
        if isinstance(X, pd.Series):
            X = X.astype(str).tolist() 
        if isinstance(y, pd.Series):
            y = y.astype(str).tolist()
        
        self.model.train(X, y)
        return self
    
    def getProba(self,X):
        if isinstance(X, pd.DataFrame):
            X = X.iloc[:, 0]
        if isinstance(X, pd.Series):
            X = X.tolist()
        
        return pd.DataFrame(self.model.predict(X))

    def predict(self, X):
        return self.getProba(X).idxmax(axis=1).map({'0.0': 0, '1.0': 1}).astype(int)