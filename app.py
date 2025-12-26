from flask import Flask, render_template, request
import numpy as np
import joblib
import warnings
from functools import lru_cache
import time

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

app = Flask(__name__)

# Load model once at startup
print("Loading model...")
start_time = time.time()
model = joblib.load("../final_car_price_model.pkl")
load_time = time.time() - start_time
print(f"Model loaded in {load_time:.2f} seconds")

# Cache for predictions to avoid recomputing identical inputs
@lru_cache(maxsize=100)
def cached_predict(year, km, fuel, seller, transmission, owner):
    input_data = np.array([[year, km, fuel, seller, transmission, owner]])
    return model.predict(input_data)[0]

@app.route("/", methods=["GET", "POST"])
def home():
    price = None

    if request.method == "POST":
        year = int(request.form["year"])
        km = int(request.form["km"])
        fuel = int(request.form["fuel"])
        seller = int(request.form["seller"])
        transmission = int(request.form["transmission"])
        owner = int(request.form["owner"])

        # Use cached prediction for performance
        predict_start = time.time()
        price = cached_predict(year, km, fuel, seller, transmission, owner)
        predict_time = time.time() - predict_start

        # Print the predicted price to the terminal with timing
        print(f"Predicted Price for input (Year: {year}, KM: {km}, Fuel: {fuel}, Seller: {seller}, Transmission: {transmission}, Owner: {owner}): ₹ {price:.2f} (Prediction time: {predict_time:.4f}s)")

    return render_template("index.html", price=price)

if __name__ == "__main__":
    app.run(debug=True)
