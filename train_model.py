# pandas is a powerful data manipulation library in Python
# used to handle and analyze data efficiently.Ex excel sheets, CSV files, and SQL databases.
# as is the predefined keyyword used to assin short cut names ex pd
import pandas as pd
# Sklearn is a popular machine learning library in Python
# linear regression is a basic and commonly used algorithm for predictive modeling( e.g., predicting continuous values).
from sklearn.linear_model import LinearRegression
# joblib is a library used for serializing and deserializing Python objects,
# commonly used to save and load machine learning models.
import joblib

# define data
data ={
    "size":[1500, 1600, 1700, 1800, 1900],
    "bedrooms":[3, 3, 4, 4, 5],
    "price":[3000000, 3200000, 3400000, 3600000, 3800000]
}

# create a DataFrame from the data dictionary
df = pd.DataFrame(data)

# define features (X) and target variable (y)
X = df[["size", "bedrooms"]]
y = df["price"]

# create a Linear Regression model
model = LinearRegression()
# train the model using the features and target variable
model.fit(X, y)
# save the trained model to a file named 'house_price_model.pkl'
joblib.dump(model, "house_price_model.pkl")
print("Model trained and saved as 'house_price_model.pkl'")