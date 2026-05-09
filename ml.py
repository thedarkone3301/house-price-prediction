import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

np.random.seed(42)

num_samples = 5000

area = np.random.randint(500, 5000, num_samples)

bedrooms = np.random.randint(1, 7, num_samples)

bathrooms = np.random.randint(1, 5, num_samples)

age = np.random.randint(0, 30, num_samples)

garage = np.random.randint(0, 3, num_samples)

location_rating = np.random.randint(1, 10, num_samples)

price = (
    area * 3000 +
    bedrooms * 500000 +
    bathrooms * 300000 +
    garage * 200000 +
    location_rating * 400000 -
    age * 100000 +
    np.random.randint(-500000, 500000, num_samples)
)

df = pd.DataFrame({
    "area": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age": age,
    "garage": garage,
    "location_rating": location_rating,
    "price": price
})

df.to_csv("housing_dataset.csv", index=False)

print("\nDataset Preview:\n")
print(df.head())

X = df.drop("price", axis=1)

y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("\nModel Performance:\n")

print("Mean Absolute Error:", mae)

print("Mean Squared Error:", mse)

print("R2 Score:", r2)

new_house = pd.DataFrame({
    "area": [2500],
    "bedrooms": [4],
    "bathrooms": [3],
    "age": [5],
    "garage": [2],
    "location_rating": [8]
})

predicted_price = model.predict(new_house)

print("\nPredicted House Price:")

print(f"₹ {predicted_price[0]:,.2f}")

plt.figure(figsize=(8, 6))

plt.scatter(y_test, predictions)

plt.xlabel("Actual Prices")

plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted House Prices")

plt.show()