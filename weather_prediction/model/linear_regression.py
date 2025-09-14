import pandas as pd
import numpy as np
from numpy.random import randint
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def prep_features(df):
    df = df.loc[:, ["date", "tmax"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["tmax"] = df["tmax"].round(1)
    df["prev_tmaxs"] = df["tmax"].rolling(window=30).mean()
    df_clean = df.dropna(subset=["prev_tmaxs"]).copy()
    date_ordinals = df_clean["date"].map(pd.Timestamp.toordinal).to_numpy().reshape(-1, 1)
    prev_7 = df_clean["prev_tmaxs"].to_numpy().reshape(-1, 1)
    X = np.hstack([date_ordinals, prev_7])
    y = df_clean["tmax"].to_numpy()
    return X, y


def train_linear_regression(X,y):
    X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,shuffle=False)

    model = LinearRegression()
    model.fit(X_train,y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test,y_pred)
    print("MSE: ",mse)
    return model, (X_train,X_test,y_train,y_test)


def predict_next_n_days(model,last_known_7,start_date,n_days):
    ordinal_start = pd.Timestamp(start_date).toordinal()
    last_known_day_ordinal =  last_known_7["date"].map(pd.Timestamp.toordinal).to_numpy()
    out = []
    for day in range(last_known_day_ordinal[-1],ordinal_start+n_days):
        mean_tmax = last_known_7["tmax"].mean()
        current_tmax = model.predict([[day+1,mean_tmax]])[0]
        next_date = pd.Timestamp.fromordinal(day + 1)
        new_row = pd.DataFrame({"date":[next_date],"tmax":[current_tmax]})
        last_known_7 = pd.concat([last_known_7,new_row]).tail(30)
        if day >= ordinal_start:
            out.append([pd.Timestamp.fromordinal(day+1),int(current_tmax)])
    return out







df= pd.read_parquet("../data/max_temp_berlin.parquet")
X,y = prep_features(df)

model, (X_train,X_test,y_train,y_test) = train_linear_regression(X,y)
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

# prediction for the first test sample
# pick random index
rand_idx = randint(0, len(X_test) - 1)

# get the random sample with correct shape (1,1)
X_random = X_test[rand_idx].reshape(1, -1)

# make prediction
prediction = model.predict(X_random)[0]

# convert ordinal back to date
ordinal_value = int(X_test[rand_idx][0])
date_value = pd.Timestamp.fromordinal(ordinal_value)

# get actual observed value
actual_value = y_test[rand_idx]

print(f"Date: {date_value}")
print(f"Prediction: {prediction:.1f} °C")
print(f"Actual: {actual_value:.1f} °C")

future_date = pd.Timestamp("2025-09-15")          # step 1: your date
future_ordinal = future_date.toordinal()
average_tmax=np.mean([21,23,25,23,22,21,21,19])

# step 3: predict (note the double brackets to make it 2D)
prediction = model.predict([[future_ordinal,average_tmax]])[0]

print(f"Prediction for {future_date.date()}: {prediction:.1f} °C")

#multiple day prediction very trash
df = df.loc[:, ["date", "tmax"]].copy()
df["date"] = pd.to_datetime(df["date"])
df["tmax"] = df["tmax"].round(1)
df["prev_tmaxs"] = df["tmax"].rolling(window=30).mean()
df_clean = df.dropna(subset=["prev_tmaxs"]).copy()
last_7 = df_clean.tail(7)
next_n_days = predict_next_n_days(model,last_7,"2025-09-15",10)
print(next_n_days)
