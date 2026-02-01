from flask import Flask, render_template, request
import pickle
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('titanic_logistic_model.pkl')
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(x) for x in request.form.values()]
        final_features = np.array(features).reshape(1, -1)
        prediction = model.predict(final_features)
        output = 'Survived' if prediction[0] == 1 else 'Did not survive'
        return render_template('index.html', prediction=output)
    except Exception as e:
        return render_template('index.html', prediction_text='Error: {}'.format(str(e)))


if __name__ == "__main__":
    app.run(debug=True)    