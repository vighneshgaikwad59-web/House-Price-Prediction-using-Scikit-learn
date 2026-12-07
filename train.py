from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
import joblib

print("Loading dataset...")

data = fetch_california_housing()

x = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print(f"Total records: {x.shape[0]}")

X_train,X_test,y_train,y_test=train_test_split(x,y,
                                               test_size=0.2,#means 20% of the rows are kept for testing, and the other 80% are used for training.
                                               random_state=42)
# traning a model  
model=RandomForestRegressor(
    n_estimators=100,# make 100 treees more tress means accuraties increase , train become slow  
    random_state=42#every run shuffles the same way, so your result is the same each time.
)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
mae=mean_absolute_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)

print(f"average error ${mae *100000:,.0f}")#,.0f fromating measn not decmila places  dont change commet but do correction
print(f"R2 score: {r2:.3f}")


joblib.dump(model,"house_model.joblib")
joblib.dump(list(x.columns),"house_feature.joblib")
