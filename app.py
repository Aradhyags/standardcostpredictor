from flask import Flask, request, render_template_string
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load your data once at start-up
# The Excel file must be in the same directory as this script
df = pd.read_excel('master data prediction model.xlsx', engine='openpyxl')

# Extract sorted unique values for all of your dropdowns
steel_grade_values = sorted(df['Steel Grade'].dropna().unique().tolist())
steel_clean_values = sorted(df['Steel Cleanliness'].dropna().unique().tolist())
cc_th_values       = sorted(df['CC/TH'].dropna().unique().tolist())
mrpc_values        = sorted(df['MRPC'].dropna().unique().tolist())

# Define features/target and build the model as before
features = ['Net Weight', 'Steel Grade', 'Steel Cleanliness', 'CC/TH', 'MRPC']
target   = 'Standard Cost'
X, y     = df[features], df[target]

# Preprocessing pipelines
num_features = ['Net Weight']
cat_features = ['Steel Grade', 'Steel Cleanliness', 'CC/TH', 'MRPC']

numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, num_features),
    ('cat', cat_transformer, cat_features)
])

# RandomForest model
rf = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(n_estimators=300, random_state=42))
])
rf.fit(X, y)

# Compute an R² on a hold-out split for reference
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf_test = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(n_estimators=300, random_state=42))
])
rf_test.fit(X_train, y_train)
r2_val = r2_score(y_test, rf_test.predict(X_test))

# Flask app and updated template with CSS
app = Flask(__name__)
html_template = """
<!doctype html>
<html>
  <head>
    <title>Standard Cost Prediction</title>
    <style>
      body {
        font-family: Arial, sans-serif;
        background-color: #f4f4f4;
        padding: 20px;
      }
      h1 {
        color: #333;
      }
      form {
        background: #fff;
        padding: 20px;
        border-radius: 8px;
        box-shadow: 0 0 10px rgba(0,0,0,0.1);
        max-width: 500px;
        margin: auto;
      }
      input[type="text"], select {
        width: 100%;
        padding: 8px;
        margin: 10px 0;
        border: 1px solid #ccc;
        border-radius: 4px;
      }
      input[type="submit"] {
        background-color: #007BFF;
        color: white;
        padding: 10px 15px;
        border: none;
        border-radius: 4px;
        cursor: pointer;
      }
      input[type="submit"]:hover {
        background-color: #0056b3;
      }
      .result {
        max-width: 500px;
        margin: 20px auto;
        background: #e9ffe9;
        padding: 15px;
        border: 1px solid #b2d8b2;
        border-radius: 4px;
      }
    </style>
  </head>
  <body>
    <h1>Predict Standard Cost of Component</h1>
    <form method="post">
      Net Weight: <input type="text" name="net_weight" required><br>
      Steel Grade:
      <select name="steel_grade">
        {% for val in steel_grade_values %}<option value="{{ val }}">{{ val }}</option>{% endfor %}
      </select><br>
      Steel Cleanliness:
      <select name="steel_cleanliness">
        {% for val in steel_clean_values %}<option value="{{ val }}">{{ val }}</option>{% endfor %}
      </select><br>
      CC/TH:
      <select name="cc_th">
        {% for val in cc_th_values %}<option value="{{ val }}">{{ val }}</option>{% endfor %}
      </select><br>
      MRPC:
      <select name="mrpc">
        {% for val in mrpc_values %}<option value="{{ val }}">{{ val }}</option>{% endfor %}
      </select><br>
      <input type="submit" value="Predict">
    </form>

    {% if prediction is defined %}
      <div class="result">
        <h2>Prediction Result</h2>
        <p><strong>Predicted Standard Cost:</strong> {{ prediction }}</p>
        <p><strong>Model R²:</strong> {{ r2 }}</p>
      </div>
    {% endif %}
  </body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            nw = float(request.form['net_weight'])
        except ValueError:
            nw = None
        sg = request.form['steel_grade']
        sc = request.form['steel_cleanliness']
        ct = request.form['cc_th']
        mr = request.form['mrpc']

        input_df = pd.DataFrame({
            'Net Weight': [nw],
            'Steel Grade': [sg],
            'Steel Cleanliness': [sc],
            'CC/TH': [ct],
            'MRPC': [mr]
        })
        pred = rf.predict(input_df)[0]
        return render_template_string(
            html_template,
            prediction=f"{pred:.2f}",
            r2=f"{r2_val:.3f}",
            steel_grade_values=steel_grade_values,
            steel_clean_values=steel_clean_values,
            cc_th_values=cc_th_values,
            mrpc_values=mrpc_values
        )
    return render_template_string(
        html_template,
        steel_grade_values=steel_grade_values,
        steel_clean_values=steel_clean_values,
        cc_th_values=cc_th_values,
        mrpc_values=mrpc_values
    )

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
