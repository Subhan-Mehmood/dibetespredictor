from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import pandas as pd

app = Flask(__name__)

# Load dataset
diabetes_data = pd.read_csv('Diabetes.csv')

# Split data into features and target
X = diabetes_data.drop('Outcome', axis=1)
Y = diabetes_data['Outcome']

# Standardize the features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split the data into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Hyperparameter tuning to find the best k value
param_grid = {'n_neighbors': range(1, 31)}
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
grid_search.fit(X_train, Y_train)

# Get the best model
best_knn_model = grid_search.best_estimator_

# Train the model with the best k
best_knn_model.fit(X_train, Y_train)

# Evaluate model
Y_pred_knn = best_knn_model.predict(X_test)
accuracy_knn = accuracy_score(Y_test, Y_pred_knn) * 100

@app.route('/')
def home():
    return render_template('index.html', accuracy_knn=accuracy_knn)

@app.route('/predict', methods=['POST'])
def predict():
    pregnancies = float(request.form['Pregnancies'])
    glucose = float(request.form['Glucose'])
    blood_pressure = float(request.form['BloodPressure'])
    skin_thickness = float(request.form['SkinThickness'])
    insulin = float(request.form['Insulin'])
    bmi = float(request.form['BMI'])
    diabetes_pedigree = float(request.form['DiabetesPedigreeFunction'])
    age = float(request.form['Age'])
    
    user_data = pd.DataFrame({
        'Pregnancies': [pregnancies],
        'Glucose': [glucose],
        'BloodPressure': [blood_pressure],
        'SkinThickness': [skin_thickness],
        'Insulin': [insulin],
        'BMI': [bmi],
        'DiabetesPedigreeFunction': [diabetes_pedigree],
        'Age': [age]
    })

    # Scale user data
    user_data = scaler.transform(user_data)

    user_prediction = best_knn_model.predict(user_data)

    if user_prediction[0] == 1:
        result = "The model predicts that the person is likely to have diabetes. Here are some recommendations:\n"
        return render_template('index.html', prediction_text=result, is_diabetic=True, accuracy_knn=accuracy_knn)
    else:
        result = "The model predicts that the person is not likely to have diabetes."
        return render_template('index.html', prediction_text=result, is_diabetic=False, accuracy_knn=accuracy_knn)


@app.route('/index.html')
def index():
    return render_template('index.html')

@app.route('/blog.html')
def blog():
    return render_template('blog.html')

@app.route('/bmi.html')
def bmi():
    return render_template('bmi.html')

@app.route('/age.html')
def age():
    return render_template('age.html')

@app.route('/aboutus.html')
def aboutus():
    return render_template('aboutus.html')

@app.route('/complications.html')
def complications():
    return render_template('complications.html')

@app.route('/dietplans.html')
def dietplans():
    return render_template('dietplans.html')

@app.route('/exercise.html')
def exercise():
    return render_template('exercise.html')

@app.route('/gestational.html')
def gestational():
    return render_template('gestational.html')

@app.route('/healthy-eating.html')
def healthyeating():
    return render_template('healthy-eating.html')

@app.route('/innovations.html')
def innovations():
    return render_template('innovations.html')

@app.route('/medications.html')
def medications():
    return render_template('medications.html')

@app.route('/mental-health.html')
def mentalhealth():
    return render_template('mental-health.html')

@app.route('/monitoring.html')
def monitoring():
    return render_template('monitoring.html')

@app.route('/precautions.html')
def precautions():
    return render_template('precautions.html')

@app.route('/type1.html')
def type1():
    return render_template('type1.html')

@app.route('/type2.html')
def type2():
    return render_template('type2.html')

if __name__ == '__main__':
    app.run(debug=True)
