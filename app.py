from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model and encoders
model = joblib.load("catboost_loan_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        try:
            # Encode categorical inputs exactly as in training
            data = {
                "id": [0],
                "person_age": [int(request.form["person_age"])],
                "person_income": [int(request.form["person_income"])],
                "person_home_ownership": [label_encoders['person_home_ownership'].transform([request.form["person_home_ownership"]])[0]],
                "person_emp_length": [int(request.form["person_emp_length"])],
                "loan_intent": [label_encoders['loan_intent'].transform([request.form["loan_intent"]])[0]],
                "loan_grade": [label_encoders['loan_grade'].transform([request.form["loan_grade"]])[0]],
                "loan_amnt": [int(request.form["loan_amnt"])],
                "loan_int_rate": [float(request.form["loan_int_rate"])],
                "loan_percent_income": [float(request.form["loan_percent_income"])],
                "cb_person_default_on_file": [label_encoders['cb_person_default_on_file'].transform([request.form["cb_person_default_on_file"]])[0]],
                "cb_person_cred_hist_length": [int(request.form["cb_person_cred_hist_length"])]
            }

            sample_df = pd.DataFrame(data)
            pred = model.predict(sample_df)[0]

            status_map = {0: "Approved / Low Risk", 1: "unapproved / High Risk"}
            prediction = status_map[pred]

        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
