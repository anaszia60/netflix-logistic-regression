import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.dummy import DummyClassifier

df = pd.read_csv('netflix_titles_cleaned.csv')

features = ['duration_num', 'release_year', 'rating', 'country', 'cast_count']
X = df[features]
Y = df['type']

X['duration_num'] = X['duration_num'].fillna(X['duration_num'].mean())
X['rating'] = X['rating'].fillna('Unknown')
X['country'] = X['country'].fillna('Unknown')

for col in ['rating', 'country']:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

le_target = LabelEncoder()
Y = le_target.fit_transform(Y)

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Model accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le_target.classes_))


sample = X_test.copy()
sample['actual'] = le_target.inverse_transform(y_test)
sample['predicted'] = le_target.inverse_transform(y_pred)
print("\nSample predictions:")
print(sample[['duration_num', 'rating', 'country', 'cast_count', 'actual', 'predicted']].head(10))

#
dummy = DummyClassifier(strategy='most_frequent')
dummy.fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)
print("\nDummy model accuracy:", accuracy_score(y_test, dummy_pred))


X_wo_duration = X.drop(columns=['duration_num'])
X_train2, X_test2, y_train2, y_test2 = train_test_split(X_wo_duration, Y, test_size=0.2, random_state=42)

model2 = LogisticRegression(max_iter=1000)
model2.fit(X_train2, y_train2)
y_pred2 = model2.predict(X_test2)
print("Accuracy without duration_num:", accuracy_score(y_test2, y_pred2))
