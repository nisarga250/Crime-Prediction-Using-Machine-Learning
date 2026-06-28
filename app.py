# app.py
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, send_file
import sqlite3
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import os
from datetime import datetime
import warnings
import folium
from folium.plugins import HeatMap
from functools import lru_cache
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Change this in production!
app.config['DATABASE'] = 'crime_prediction.db'

# Login required decorator (custom implementation without Flask-Login)
def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'error')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Initialize database
def init_db():
    with sqlite3.connect(app.config['DATABASE']) as conn:
        with app.open_resource('schema.sql', mode='r') as f:
            conn.cursor().executescript(f.read())
        conn.commit()

# Database connection helper
def get_db():
    conn = sqlite3.connect(app.config['DATABASE'])
    conn.row_factory = sqlite3.Row
    return conn

# Load ML model and preprocessing objects
def load_ml_objects():
    try:
        model = joblib.load('crime_prediction_model.pkl')
        scaler = joblib.load('scaler.pkl')
        label_encoders = joblib.load('label_encoders.pkl')
        crime_le = joblib.load('crime_label_encoder.pkl')
        
        with open('feature_names.txt', 'r') as f:
            features = [line.strip() for line in f]
        with open('numerical_columns.txt', 'r') as f:
            numerical_cols = [line.strip() for line in f]
            
        return model, scaler, label_encoders, crime_le, features, numerical_cols
    except Exception as e:
        print(f"Error loading ML objects: {e}")
        return None, None, None, None, None, None

# Load ML objects at startup
model, scaler, label_encoders, crime_le, features, numerical_cols = load_ml_objects()

# Debug function to check feature alignment
def debug_features():
    print("=== DEBUG FEATURE INFORMATION ===")
    print(f"Expected features ({len(features)}): {features}")
    print(f"Numerical columns: {numerical_cols}")
    if model:
        print(f"Model expects {model.n_features_in_} features")
    print("=================================")

# Call debug on startup
debug_features()

# Indian cities for dropdown
INDIAN_CITIES = [
    'Delhi', 'Mumbai', 'Chennai', 'Bangalore', 'Kolkata', 'Hyderabad',
    'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow', 'Kanpur', 'Nagpur',
    'Indore', 'Thane', 'Bhopal', 'Visakhapatnam', 'Patna', 'Ghaziabad',
    'Ludhiana', 'Agra', 'Nashik', 'Faridabad', 'Meerut', 'Rajkot',
    'Kalyan', 'Vasai', 'Varanasi', 'Srinagar', 'Surat'
]

CITY_COORDS = {
    'Delhi': [28.6139, 77.2090], 'Mumbai': [19.0760, 72.8777], 'Chennai': [13.0827, 80.2707],
    'Bangalore': [12.9716, 77.5946], 'Kolkata': [22.5726, 88.3639], 'Hyderabad': [17.3850, 78.4867],
    'Pune': [18.5204, 73.8567], 'Ahmedabad': [23.0225, 72.5714], 'Jaipur': [26.9124, 75.7873],
    'Lucknow': [26.8467, 80.9462], 'Kanpur': [26.4499, 80.3319], 'Nagpur': [21.1458, 79.0882],
    'Indore': [22.7196, 75.8577], 'Thane': [19.2183, 72.9781], 'Bhopal': [23.2599, 77.4126],
    'Visakhapatnam': [17.6868, 83.2185], 'Patna': [25.5941, 85.1376], 'Ghaziabad': [28.6692, 77.4538],
    'Ludhiana': [30.9010, 75.8573], 'Agra': [27.1767, 78.0081], 'Nashik': [19.9975, 73.7898],
    'Faridabad': [28.4089, 77.3178], 'Meerut': [28.9845, 77.7064], 'Rajkot': [22.3039, 70.8022],
    'Kalyan': [19.2350, 73.1299], 'Vasai': [19.3919, 72.8397], 'Varanasi': [25.3176, 82.9739],
    'Srinagar': [34.0836, 74.7973], 'Surat': [21.1702, 72.8311]
}

@lru_cache(maxsize=1)
def load_dataset():
    """
    Loads and cleans crime_dataset_india.csv once (cached).
    Expects columns: City, Date of Occurrence, Time of Occurrence, Crime Description (etc.).
    """
    try:
        df = pd.read_csv('crime_dataset_india.csv')

        # Robust datetime parsing
        def try_parse(col, fmt='%m-%d-%Y %H:%M'):
            return pd.to_datetime(df[col], format=fmt, errors='coerce')

        if 'Date of Occurrence' in df.columns:
            df['Date of Occurrence'] = try_parse('Date of Occurrence')
        if 'Time of Occurrence' in df.columns:
            df['Time of Occurrence'] = try_parse('Time of Occurrence')

        # Derive time parts if present
        if 'Time of Occurrence' in df.columns:
            df['Hour'] = df['Time of Occurrence'].dt.hour
        if 'Date of Occurrence' in df.columns:
            df['Month'] = df['Date of Occurrence'].dt.month
            df['YearMonth'] = df['Date of Occurrence'].dt.to_period('M').dt.to_timestamp()

        # Attach coordinates
        df['Latitude']  = df['City'].map(lambda c: CITY_COORDS.get(str(c), [None, None])[0])
        df['Longitude'] = df['City'].map(lambda c: CITY_COORDS.get(str(c), [None, None])[1])

        # Keep only rows we can map
        df = df.dropna(subset=['Latitude', 'Longitude'])
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        # Return empty dataframe with required columns
        return pd.DataFrame(columns=['City', 'Latitude', 'Longitude', 'YearMonth'])

# Routes
@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        email = request.form['email']
        
        conn = get_db()
        try:
            conn.execute(
                'INSERT INTO users (username, password, email) VALUES (?, ?, ?)',
                (username, password, email)  # In production, hash the password!
            )
            conn.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists!', 'error')
        finally:
            conn.close()
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db()
        user = conn.execute(
            'SELECT * FROM users WHERE username = ? AND password = ?',
            (username, password)  # In production, use password hashing!
        ).fetchone()
        conn.close()
        
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials!', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    conn = get_db()
    predictions = conn.execute(
        'SELECT * FROM predictions WHERE user_id = ? ORDER BY created_at DESC LIMIT 5',
        (session['user_id'],)
    ).fetchall()
    conn.close()
    
    return render_template('dashboard.html', 
                         username=session['username'], 
                         predictions=predictions)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        try:
            # Get form data
            form_data = {
                'Victim Age': int(request.form['victim_age']),
                'Police Deployed': int(request.form['police_deployed']),
                'City': request.form['city'],
                'Victim Gender': request.form['victim_gender'],
                'Weapon Used': request.form['weapon_used'],
                'Crime Domain': request.form['crime_domain'],
                'Case Closed': request.form['case_closed'],
                'Reported_Hour': int(request.form['reported_hour']),
                'Reported_DayOfWeek': int(request.form['reported_dayofweek']),
                'Reported_Month': int(request.form['reported_month']),
                'Occurrence_Hour': int(request.form['occurrence_hour']),
                'Occurrence_DayOfWeek': int(request.form['occurrence_dayofweek']),
                'Occurrence_Month': int(request.form['occurrence_month']),
                'Reporting_Delay_Hours': float(request.form['reporting_delay_hours'])
            }
            
            print(f"Form data received: {form_data}")
            
            # Prepare feature vector in exact order of training features
            feature_vector = []
            
            for feature in features:
                print(f"Processing feature: {feature}")
                
                if feature == 'Victim Age':
                    feature_vector.append(form_data['Victim Age'])
                elif feature == 'Police Deployed':
                    feature_vector.append(form_data['Police Deployed'])
                elif feature == 'City_encoded':
                    try:
                        encoded_value = label_encoders['City'].transform([form_data['City']])[0]
                        feature_vector.append(encoded_value)
                    except ValueError:
                        feature_vector.append(0)  # Default for unseen cities
                elif feature == 'Victim Gender_encoded':
                    try:
                        encoded_value = label_encoders['Victim Gender'].transform([form_data['Victim Gender']])[0]
                        feature_vector.append(encoded_value)
                    except ValueError:
                        feature_vector.append(0)
                elif feature == 'Weapon Used_encoded':
                    try:
                        encoded_value = label_encoders['Weapon Used'].transform([form_data['Weapon Used']])[0]
                        feature_vector.append(encoded_value)
                    except ValueError:
                        feature_vector.append(0)
                elif feature == 'Crime Domain_encoded':
                    try:
                        encoded_value = label_encoders['Crime Domain'].transform([form_data['Crime Domain']])[0]
                        feature_vector.append(encoded_value)
                    except ValueError:
                        feature_vector.append(0)
                elif feature == 'Case Closed_encoded':
                    try:
                        encoded_value = label_encoders['Case Closed'].transform([form_data['Case Closed']])[0]
                        feature_vector.append(encoded_value)
                    except ValueError:
                        feature_vector.append(0)
                elif feature == 'Reported_Hour':
                    feature_vector.append(form_data['Reported_Hour'])
                elif feature == 'Reported_DayOfWeek':
                    feature_vector.append(form_data['Reported_DayOfWeek'])
                elif feature == 'Reported_Month':
                    feature_vector.append(form_data['Reported_Month'])
                elif feature == 'Occurrence_Hour':
                    feature_vector.append(form_data['Occurrence_Hour'])
                elif feature == 'Occurrence_DayOfWeek':
                    feature_vector.append(form_data['Occurrence_DayOfWeek'])
                elif feature == 'Occurrence_Month':
                    feature_vector.append(form_data['Occurrence_Month'])
                elif feature == 'Reporting_Delay_Hours':
                    feature_vector.append(form_data['Reporting_Delay_Hours'])
                else:
                    # For any unexpected features, use 0
                    feature_vector.append(0)
                    print(f"Warning: Unexpected feature '{feature}' in feature list")
            
            print(f"Final feature vector ({len(feature_vector)}): {feature_vector}")
            
            # Convert to numpy array and reshape
            feature_array = np.array(feature_vector).reshape(1, -1)
            
            # Create temporary DataFrame for scaling
            temp_df = pd.DataFrame(feature_array, columns=features)
            
            print(f"DataFrame shape before scaling: {temp_df.shape}")
            print(f"DataFrame columns: {list(temp_df.columns)}")
            
            # Scale numerical features
            temp_df[numerical_cols] = scaler.transform(temp_df[numerical_cols])
            
            print("Data scaled successfully")
            
            # Make prediction
            prediction_encoded = model.predict(temp_df)
            prediction_proba = model.predict_proba(temp_df)
            
            # Decode prediction
            predicted_crime = crime_le.inverse_transform(prediction_encoded)[0]
            confidence = max(prediction_proba[0])
            
            print(f"Prediction: {predicted_crime}, Confidence: {confidence}")
            
            # Generate SHAP explanation
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(temp_df)
            
            print(f"SHAP values type: {type(shap_values)}")
            if isinstance(shap_values, list):
                print(f"SHAP values is list with {len(shap_values)} elements")
                for i, sv in enumerate(shap_values):
                    print(f"  Class {i} shape: {sv.shape}")
            else:
                print(f"SHAP values shape: {shap_values.shape}")
            
            # Get the predicted class index
            class_idx = np.argmax(prediction_proba[0])
            print(f"Predicted class index: {class_idx}")
            
            # Extract SHAP values for the predicted class
            shap_values_flat = None
            
            if isinstance(shap_values, list):
                # Multi-class classification - list of arrays
                if len(shap_values) > class_idx:
                    class_shap_values = shap_values[class_idx]
                    print(f"Class {class_idx} SHAP values shape: {class_shap_values.shape}")
                    
                    # Flatten to 1D for single prediction
                    if len(class_shap_values.shape) == 2:
                        shap_values_flat = class_shap_values[0]
                    else:
                        shap_values_flat = class_shap_values.flatten()
                else:
                    # Fallback: use first class
                    class_shap_values = shap_values[0]
                    if len(class_shap_values.shape) == 2:
                        shap_values_flat = class_shap_values[0]
                    else:
                        shap_values_flat = class_shap_values.flatten()
            else:
                # Single array output
                print(f"Single array SHAP values shape: {shap_values.shape}")
                if len(shap_values.shape) == 2:
                    shap_values_flat = shap_values[0]
                else:
                    shap_values_flat = shap_values.flatten()
            
            print(f"Final SHAP values shape: {shap_values_flat.shape}")
            print(f"SHAP values: {shap_values_flat}")
            
            # Convert to regular Python floats
            shap_values_list = []
            for val in shap_values_flat:
                if hasattr(val, 'item'):
                    shap_values_list.append(float(val.item()))
                else:
                    shap_values_list.append(float(val))
            
            print(f"Converted SHAP values: {shap_values_list}")
            
            # Create feature importance DataFrame
            feature_importance_data = []
            for i, feature in enumerate(features):
                feature_importance_data.append({
                    'feature': feature,
                    'shap_value': shap_values_list[i]
                })
            
            feature_importance = pd.DataFrame(feature_importance_data)
            
            # Calculate absolute values for sorting
            feature_importance['abs_shap'] = feature_importance['shap_value'].abs()
            
            # Sort by absolute SHAP value
            feature_importance = feature_importance.sort_values('abs_shap', ascending=False)
            
            print(f"Feature importance sorted successfully")
            print(f"Top features: {feature_importance.head(5)[['feature', 'shap_value']].to_dict('records')}")
            
            # Plot top 10 features
            top_features = feature_importance.head(10)
            
            plt.figure(figsize=(12, 8))
            
            # Create horizontal bar plot
            colors = ['red' if x < 0 else 'blue' for x in top_features['shap_value']]
            y_pos = np.arange(len(top_features))
            
            bars = plt.barh(y_pos, top_features['shap_value'], color=colors, alpha=0.7, height=0.8)
            plt.yticks(y_pos, top_features['feature'], fontsize=11)
            plt.xlabel('SHAP Value (Impact on Prediction)', fontsize=12)
            plt.title(f'Top Features Influencing "{predicted_crime}" Prediction\nConfidence: {confidence:.2%}', fontsize=14, pad=20)
            plt.gca().invert_yaxis()
            plt.grid(axis='x', alpha=0.3, linestyle='--')
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
            
            # Add value labels on bars
            for i, (idx, row) in enumerate(top_features.iterrows()):
                value = row['shap_value']
                if abs(value) > 0.001:
                    if value < 0:
                        plt.text(value - 0.005, i, f'{value:.3f}', 
                                va='center', ha='right', fontweight='bold', fontsize=9,
                                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
                    else:
                        plt.text(value + 0.005, i, f'{value:.3f}', 
                                va='center', ha='left', fontweight='bold', fontsize=9,
                                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
            
            # Add legend
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='blue', alpha=0.7, label='Positive Impact (Supports Prediction)'),
                Patch(facecolor='red', alpha=0.7, label='Negative Impact (Opposes Prediction)')
            ]
            plt.legend(handles=legend_elements, loc='lower right', framealpha=0.9)
            
            plt.tight_layout()
            
            # Convert to base64
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', bbox_inches='tight', dpi=300, 
                       facecolor='white', edgecolor='none')
            img_buffer.seek(0)
            shap_plot_base64 = base64.b64encode(img_buffer.getvalue()).decode()
            plt.close()
            
            print("SHAP plot generated successfully")
            
            # Save prediction to database
            conn = get_db()
            conn.execute('''
                INSERT INTO predictions 
                (user_id, victim_age, police_deployed, city, victim_gender, weapon_used, 
                 crime_domain, case_closed, reported_hour, reported_dayofweek, reported_month,
                 occurrence_hour, occurrence_dayofweek, occurrence_month, reporting_delay_hours,
                 predicted_crime, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                session['user_id'], form_data['Victim Age'], form_data['Police Deployed'],
                form_data['City'], form_data['Victim Gender'], form_data['Weapon Used'],
                form_data['Crime Domain'], form_data['Case Closed'], form_data['Reported_Hour'],
                form_data['Reported_DayOfWeek'], form_data['Reported_Month'], 
                form_data['Occurrence_Hour'], form_data['Occurrence_DayOfWeek'],
                form_data['Occurrence_Month'], form_data['Reporting_Delay_Hours'],
                predicted_crime, confidence
            ))
            prediction_id = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
            conn.commit()
            conn.close()
            
            return render_template('prediction_result.html',
                                prediction=predicted_crime,
                                confidence=confidence,
                                shap_plot=shap_plot_base64,
                                form_data=form_data,
                                prediction_id=prediction_id)
            
        except Exception as e:
            print(f"Prediction error: {str(e)}")
            import traceback
            traceback.print_exc()
            flash(f'Error making prediction: {str(e)}', 'error')
            return redirect(url_for('predict'))
    
    return render_template('predict.html', cities=INDIAN_CITIES)

@app.route('/prediction_history')
@login_required
def prediction_history():
    conn = get_db()
    predictions = conn.execute(
        'SELECT * FROM predictions WHERE user_id = ? ORDER BY created_at DESC',
        (session['user_id'],)
    ).fetchall()
    conn.close()
    
    return render_template('prediction_history.html', predictions=predictions)

@app.route('/debug/features')
@login_required
def debug_features_route():
    debug_info = {
        'expected_features': features,
        'num_features_expected': len(features),
        'numerical_columns': numerical_cols,
        'model_features_in': model.n_features_in_ if model else 'Model not loaded',
        'label_encoders_loaded': list(label_encoders.keys()) if label_encoders else 'No encoders',
        'crime_classes': list(crime_le.classes_) if crime_le else 'No crime encoder'
    }
    
    return jsonify(debug_info)

@app.route('/shap_plot/<int:prediction_id>')
@login_required
def shap_plot(prediction_id):
    # This could be extended to recreate SHAP plot for historical predictions
    return "SHAP plot endpoint - to be implemented"

@app.route('/hotspots')
@login_required
def hotspots():
    """
    Interactive heatmap of crime hotspots across cities + bubble markers scaled by city counts.
    """
    df = load_dataset()

    # Base map centered on India
    m = folium.Map(location=[20.5937, 78.9629], zoom_start=5, tiles="CartoDB positron")

    # Heat layer
    # Heat layer with green → yellow → red gradient
    heat_points = df[['Latitude', 'Longitude']].values.tolist()
    if heat_points:
        intensities=np.linspace(0.1,1,len(heat_points))
        weighted_points=[[lat,lon,float(intensity)]for (lat,lon),intensity in zip(heat_points,intensities)]
        HeatMap(
            weighted_points,
            radius=20,
            blur=10,
            min_opacity=0.4,
            gradient={0.0: 'green', 0.3: 'lime', 0.6: 'yellow', 0.9: 'orange',1.0:'red'}
            ).add_to(m)

    # City bubbles: size ~ crime count
    city_counts = df['City'].value_counts()
    for city, count in city_counts.items():
        if city in CITY_COORDS:
            lat, lon = CITY_COORDS[city]
            folium.CircleMarker(
                location=[lat, lon],
                radius=min(5 + count / 20, 22),
                popup=folium.Popup(html=f"<b>{city}</b><br>Incidents: {int(count)}", max_width=200),
                color="#d62728",
                fill=True,
                fill_opacity=0.55
            ).add_to(m)

    return m.get_root().render()

@app.route('/trends.png')
@login_required
def trends_png():
    """
    Line chart: monthly incident trends for top 5 cities.
    Returns a PNG suitable for <img src="/trends.png"> embedding.
    """
    df = load_dataset()
    from io import BytesIO

    # Guard: need YearMonth and City
    if 'YearMonth' not in df.columns or 'City' not in df.columns:
        return "Dataset missing required time columns", 500

    # Top 5 cities by total incidents
    top_cities = df['City'].value_counts().head(5).index.tolist()
    monthly = (
        df[df['City'].isin(top_cities)]
        .groupby(['YearMonth', 'City'])
        .size()
        .reset_index(name='count')
        .pivot(index='YearMonth', columns='City', values='count')
        .fillna(0)
        .sort_index()
    )

    # Plot
    plt.figure(figsize=(12, 6))
    for city in top_cities:
        if city in monthly.columns:
            plt.plot(monthly.index, monthly[city], marker='o', linewidth=2, label=city)

    plt.title('Monthly Crime Trends — Top Cities')
    plt.xlabel('Month')
    plt.ylabel('Incidents')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    return send_file(buf, mimetype='image/png')

if __name__ == '__main__':
    if not os.path.exists(app.config['DATABASE']):
        init_db()
    app.run(debug=True)