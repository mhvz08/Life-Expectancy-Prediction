from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/result', methods=['POST'])
def result():
    try:
        # Get the 18 numerical input features in model order
        feature_names = [
            "Adult Mortality",
            "Infant Deaths",
            "Alcohol",
            "Percentage Expenditure",
            "Hepatitis B",
            "Measles",
            "BMI",
            "Under-Five Deaths",
            "Polio",
            "Total expenditure",
            "Diphtheria",
            "HIV/AIDS",
            "GDP",
            "Population",
            "Thinness 1-19 years",
            "Thinness 5-9 years",
            "Income composition of resources",
            "Schooling"
        ]

        features = [
            float(request.form[name])
            for name in feature_names
        ]

        prediction = model.predict(
            np.array(features).reshape(1, 18)
        )[0]

        return render_template(
            "index.html",
            prediction=f"Life Expectancy: {prediction:.2f} years"
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            prediction="Please enter valid numerical values in all fields."
        )


if __name__ == '__main__':
    app.run(debug=True)
