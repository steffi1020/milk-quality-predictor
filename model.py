"""Course-project model; not a food-safety diagnostic tool."""
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
FEATURES = ['Temprature', 'Fat', 'Odor', 'Taste', 'Turbidity', 'Colour']

def load_data():
    raw = pd.read_csv(ROOT / 'milknew.csv')
    data = raw.loc[~((raw.Temprature == 90) & (raw.Grade == 'low'))].copy()
    return raw, data[FEATURES], data.Grade

def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, solver='lbfgs'))

def evaluate():
    raw, X, y = load_data()
    groups = pd.util.hash_pandas_object(X, index=False)
    row = train_test_split(range(len(X)), test_size=0.3, random_state=42, stratify=y)
    grp = next(GroupShuffleSplit(n_splits=1,test_size=0.3,random_state=42).split(X,y,groups))
    report = {'raw_rows':len(raw), 'retained_rows':len(X), 'duplicate_full_rows':int(raw.duplicated().sum())}
    for title, (train,test) in [('row_split',row),('group_split',grp)]:
        m = new_model().fit(X.iloc[train],y.iloc[train])
        pred = m.predict(X.iloc[test])
        report[title] = {'train_rows':len(train),'test_rows':len(test),
            'accuracy':float(accuracy_score(y.iloc[test],pred)),
            'macro_f1':float(f1_score(y.iloc[test],pred,average='macro')),
            'shared_feature_patterns':len(set(groups.iloc[train]) & set(groups.iloc[test]))}
    return report

def train_demo():
    _,X,y = load_data()
    return new_model().fit(X,y)

if __name__ == '__main__':
    import json
    print(json.dumps(evaluate(), indent=2))
