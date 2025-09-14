import pandas as pd
from sklearn.linear_model import LogisticRegression

def read_csv(filepath):
    df= pd.read_csv(filepath)
    return df

def feature_prep(df):
    df["Gender"]= df["Gender"].map({"Female":0, "Male":1})
    df["EstimatedSalary"]= df["EstimatedSalary"]/1000
    X = df[["Gender","Age","EstimatedSalary"]]
    y = df["Purchased"]
    return X,y


df = read_csv('../data/Social_Network_Ads.csv')
X,y = feature_prep(df)
model = LogisticRegression()
model.fit(X,y)


print("Intercept (β0):", model.intercept_)
print("Coefficients (β1...βp):", model.coef_)


print(df.head())