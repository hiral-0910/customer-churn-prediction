import sys
import os


from flask import Flask, render_template, request
import joblib
from pathlib import Path
from pipeline.utils import preprocess_input
from logger import setup_logging
from config import MODEL_PATH


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

app = Flask(__name__, template_folder=str(TEMPLATE_DIR), static_folder=str(STATIC_DIR))


model = None
try:
	model = joblib.load(MODEL_PATH)
	if hasattr(model, 'named_steps') and 'scaler' in model.named_steps and hasattr(model.named_steps['scaler'], 'feature_names_in_'):
		df_columns = model.named_steps['scaler'].feature_names_in_
	else:
		df_columns = None
except Exception as load_err:
	
	setup_logging(prefix="app")
	import logging
	logging.exception("Failed to load model from %s", MODEL_PATH)
	df_columns = None


@app.route('/')
def home():
	return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
	if request.method == 'POST':
		user_input = {
			'gender': request.form['gender'],
			'SeniorCitizen': request.form['SeniorCitizen'],
			'Partner': request.form['Partner'],
			'Dependents': request.form['Dependents'],
			'PhoneService': request.form['PhoneService'],
			'MultipleLines': request.form['MultipleLines'],
			'InternetService': request.form['InternetService'],
			'OnlineSecurity': request.form['OnlineSecurity'],
			'OnlineBackup': request.form['OnlineBackup'],
			'DeviceProtection': request.form['DeviceProtection'],
			'TechSupport': request.form['TechSupport'],
			'StreamingTV': request.form['StreamingTV'],
			'StreamingMovies': request.form['StreamingMovies'],
			'Contract': request.form['Contract'],
			'PaperlessBilling': request.form['PaperlessBilling'],
			'PaymentMethod': request.form['PaymentMethod'],
			'tenure': float(request.form['tenure']),
			'MonthlyCharges': float(request.form['MonthlyCharges']),
			'TotalCharges': float(request.form['TotalCharges'])
		}

		if model is None or df_columns is None:
			prediction_text = "Model unavailable. Please try again after setup."
			return render_template('index.html', prediction_text=prediction_text, user_input=user_input)

	
		input_df = preprocess_input(user_input, df_columns)

		pred = model.predict(input_df)[0]
		prediction_text = "Customer will churn" if pred == 1 else "Customer will not churn"

	
		prob = getattr(model, 'predict_proba', None)
		if callable(prob):
			proba_value = model.predict_proba(input_df)[0][1]
			user_input['confidence'] = f"{proba_value:.2%}"
		else:
			user_input['confidence'] = "N/A"

	
		return render_template('index.html', prediction_text=prediction_text, user_input=user_input)


@app.route('/report', methods=['POST'])
def report():
	user_input = request.form.to_dict()
	prediction_text = user_input.pop('prediction', 'No prediction')
	return render_template('report.html', prediction_text=prediction_text, user_input=user_input)


if __name__ == '__main__':
	setup_logging(prefix="app")
	app.run(host='0.0.0.0', port=5000, debug=True)
