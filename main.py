from tpot import TPOTClassifier
from sklearn.model_selection import train_test_split
import numpy as np 
import pandas as pd
from sklearn.metrics import accuracy_score
import joblib


dataset = pd.read_csv('telescope_data.csv')
print(dataset.columns.tolist())
print(dataset.head())

# read dataset
dataset = pd.read_csv('telescope_data.csv')

# clean data
shuffle_data = dataset.iloc[np.random.permutation(len(dataset))]
data = shuffle_data.reset_index(drop=True)
data = data.drop('Unnamed: 0', axis=1)  # drop useless index column

data['class'] = data['class'].map({'g':0,'h':1})
tele_class = data['class'].values


# Fitting model
training_indeces, validation_indeces = train_test_split(data.index, stratify=tele_class,
                                                        train_size=0.75, test_size=0.25)
tpot = TPOTClassifier(generations=5, verbose=2)
tpot.fit(data.drop('class', axis=1).loc[training_indeces].values,
         data.loc[training_indeces, 'class'].values)

tpot.score(data.drop('class', axis=1).loc[validation_indeces].values,
           data.loc[validation_indeces, 'class'].values)

# Get accuracy score
X_val = data.drop('class', axis=1).loc[validation_indeces].values
y_val = data.loc[validation_indeces, 'class'].values

predictions = tpot.predict(X_val)
print("Accuracy:", accuracy_score(y_val, predictions))

# Save just the best fitted pipeline
joblib.dump(tpot.fitted_pipeline_, 'best_pipeline.joblib')
print("Model saved!")