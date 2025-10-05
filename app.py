# ----------------- app.py ----------------- #
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import re
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend for servers
import matplotlib.pyplot as plt
from datetime import datetime

# ML imports for AI Prediction
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import numpy as np

# -------------------- App Configuration -------------------- #
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "supersecretkey")
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# -------------------- Database Setup -------------------- #
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+mysqlconnector://flaskuser:flaskpassword@localhost:3306/my_flask_db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# -------------------- Upload & Graph Setup -------------------- #
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
GRAPH_FOLDER = os.path.join(BASE_DIR, "static", "graphs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(GRAPH_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {'csv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB

# History tracking
graph_history = []

# -------------------- Helper Functions -------------------- #
EMAIL_REGEX = re.compile(r"^[\w\.-]+@[\w\.-]+\.\w+$")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def is_valid_email(email: str) -> bool:
    return bool(EMAIL_REGEX.match(email))

def is_strong_password(pw: str) -> bool:
    return len(pw) >= 8 and re.search(r"[A-Z]", pw) and re.search(r"[a-z]", pw) and re.search(r"\d", pw)

# -------------------- Database Model -------------------- #
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

# -------------------- Routes -------------------- #
@app.route('/')
def home():
    username = session.get('user_name')
    return render_template('home.html', username=username)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/features')
def features():
    return render_template('features.html', history=graph_history)

# -------------------- SIGN UP -------------------- #
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        if not name or not email or not password:
            flash("All fields are required.", "danger")
            return redirect(url_for('signup'))

        if not is_valid_email(email):
            flash("Please enter a valid email address.", "danger")
            return redirect(url_for('signup'))

        if not is_strong_password(password):
            flash("Password must be at least 8 characters and include uppercase, lowercase, and a number.", "danger")
            return redirect(url_for('signup'))

        if User.query.filter_by(email=email).first():
            flash("Email already registered. Please login.", "warning")
            return redirect(url_for('login'))

        hashed = generate_password_hash(password)
        db.session.add(User(name=name, email=email, password=hashed))
        db.session.commit()
        flash("Signup successful! Please login.", "success")
        return redirect(url_for('login'))

    return render_template('signup.html')

# -------------------- LOGIN -------------------- #
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['user_name'] = user.name
            flash("Login successful!", "success")
            return redirect(url_for('home'))
        else:
            flash("Invalid email or password.", "danger")
            return redirect(url_for('login'))

    return render_template('login.html')

# -------------------- LOGOUT -------------------- #
@app.route('/logout')
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for('login'))

# -------------------- Upload CSV -------------------- #
@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'user_id' not in session:
        flash("Please login first.", "warning")
        return redirect(url_for('login'))

    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            flash('No file selected', 'danger')
            return redirect(request.url)

        if allowed_file(file.filename):
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            try:
                df = pd.read_csv(filepath, low_memory=False, on_bad_lines='skip', quoting=3)
            except Exception as e:
                flash(f"Failed to read CSV: {e}", 'danger')
                return redirect(request.url)

            session['filename'] = file.filename
            session['columns'] = df.columns.tolist()
            flash('File uploaded successfully!', 'success')
            return redirect(url_for('analysis'))

        else:
            flash('Only CSV files are allowed!', 'danger')
            return redirect(request.url)

    return render_template('upload.html')

# -------------------- Analysis & Graph Generation -------------------- #
@app.route('/analysis', methods=['GET', 'POST'])
def analysis():
    if 'user_id' not in session:
        flash("Please login first.", "warning")
        return redirect(url_for('login'))

    filename = session.get('filename')
    columns = session.get('columns', [])
    graph_url = None

    if not filename:
        flash("Please upload a CSV first.", "warning")
        return redirect(url_for('upload'))

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    try:
        df = pd.read_csv(filepath, low_memory=False, on_bad_lines='skip', quoting=3)
        df.columns = df.columns.str.strip()
    except Exception as e:
        flash(f"Failed to read CSV: {e}", 'danger')
        return redirect(url_for('upload'))

    if request.method == 'POST':
        col_x = request.form.get('col_x')
        col_y = request.form.get('col_y')

        if col_x in df.columns and col_y in df.columns:
            plt.figure(figsize=(8,5))
            plt.scatter(df[col_x], df[col_y], alpha=0.6, edgecolors='w')
            plt.xlabel(col_x)
            plt.ylabel(col_y)
            plt.title(f"{col_x} vs {col_y}")

            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            graph_filename = f"{col_x}_vs_{col_y}_{timestamp}.png"
            graph_path = os.path.join(GRAPH_FOLDER, graph_filename)
            plt.savefig(graph_path)
            plt.close()

            graph_url = url_for('static', filename=f"graphs/{graph_filename}")

            # Add to history
            graph_history.append({
                "filename": graph_filename,
                "col_x": col_x,
                "col_y": col_y,
                "timestamp": timestamp,
                "url": graph_url
            })

            flash(f"Graph generated: {col_x} vs {col_y}", 'success')

    return render_template('analysis.html', filename=filename, columns=columns, graph_url=graph_url)

# -------------------- History -------------------- #
@app.route('/history')
def history():
    if 'user_id' not in session:
        flash("Please login first.", "warning")
        return redirect(url_for('login'))

    filtered_history = []
    for g in graph_history:
        if any(keyword in g['col_x'].lower() or keyword in g['col_y'].lower() for keyword in ['nutrient', 'moisture', 'plant']):
            filtered_history.append(g)

    return render_template('history.html', history=filtered_history[::-1])

# -------------------- AI Suggestions -------------------- #
@app.route('/ai_suggestions')
def ai_suggestions():
    filename = session.get('filename')
    if not filename:
        flash("Please upload a CSV first.", "warning")
        return redirect(url_for('upload'))

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    try:
        df = pd.read_csv(filepath, low_memory=False, on_bad_lines='skip', quoting=3)
        df.columns = df.columns.str.strip()
    except Exception as e:
        flash(f"Failed to read CSV: {e}", 'danger')
        return redirect(url_for('upload'))

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    suggestions = []

    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr().abs()
        corr_pairs = corr_matrix.unstack().sort_values(ascending=False).drop_duplicates()
        for (col_x, col_y), corr_value in corr_pairs.items():
            if col_x != col_y and corr_value > 0.5:
                suggestions.append({
                    "title": f"{col_x} vs {col_y} (corr={corr_value:.2f})",
                    "x": col_x,
                    "y": col_y
                })
        suggestions = suggestions[:5]
    else:
        suggestions = [{"title": f"{numeric_cols[i]} vs {numeric_cols[i+1]}", "x": numeric_cols[i], "y": numeric_cols[i+1]} 
                       for i in range(len(numeric_cols)-1)]

    return render_template('ai_suggestions.html', suggestions=suggestions, filename=filename)

@app.route('/generate_suggestion')
def generate_suggestion():
    col_x = request.args.get('col_x')
    col_y = request.args.get('col_y')
    filename = session.get('filename')

    if not filename:
        flash("Please upload a CSV first.", "warning")
        return redirect(url_for('upload'))

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    try:
        df = pd.read_csv(filepath, low_memory=False, on_bad_lines='skip', quoting=3)
        df.columns = df.columns.str.strip()
    except Exception as e:
        flash(f"Failed to read CSV: {e}", 'danger')
        return redirect(url_for('upload'))

    if col_x not in df.columns or col_y not in df.columns:
        flash(f"Invalid column selection: '{col_x}' or '{col_y}' not found in CSV.", "danger")
        return redirect(url_for('ai_suggestions'))

    plt.figure(figsize=(8,5))
    plt.scatter(df[col_x], df[col_y], alpha=0.6, edgecolors='w')
    plt.xlabel(col_x)
    plt.ylabel(col_y)
    plt.title(f"{col_x} vs {col_y} (AI Suggestion)")

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    graph_filename = f"suggestion_{col_x}_vs_{col_y}_{timestamp}.png"
    graph_path = os.path.join(GRAPH_FOLDER, graph_filename)
    plt.savefig(graph_path)
    plt.close()

    graph_url = url_for('static', filename=f'graphs/{graph_filename}')
    graph_history.append({
        "filename": graph_filename,
        "col_x": col_x,
        "col_y": col_y,
        "timestamp": timestamp,
        "url": graph_url
    })

    flash(f"AI suggestion graph generated: {col_x} vs {col_y}", 'success')
    return render_template('analysis.html', filename=filename, columns=df.columns.tolist(), graph_url=graph_url)

# -------------------- AI Prediction (Plant Success) -------------------- #
@app.route('/ai_pridiction', methods=['GET', 'POST'])
def ai_pridiction():
    if 'user_id' not in session:
        flash("Please login first.", "warning")
        return redirect(url_for('login'))

    filename = session.get('filename')
    if not filename:
        flash("Please upload a CSV first.", "warning")
        return redirect(url_for('upload'))

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    try:
        df = pd.read_csv(filepath, low_memory=False, on_bad_lines='skip', quoting=3)
        df.columns = df.columns.str.strip()
    except Exception as e:
        flash(f"Failed to read CSV: {e}", 'danger')
        return redirect(url_for('upload'))

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    prediction_result = None
    graph_url = None

    if request.method == 'POST':
        feature_cols = request.form.getlist('feature_cols')
        target_col = request.form.get('target_col', 'Plant')

        if not feature_cols:
            flash("Please select at least one feature column.", "danger")
            return redirect(request.url)

        X = df[feature_cols].copy()
        y = df[target_col].copy()

        encoders = {}
        for col in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le

        target_le = LabelEncoder()
        y_encoded = target_le.fit_transform(y.astype(str))

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y_encoded)

        probs = model.predict_proba(X)
        success_ratios = probs.mean(axis=0) * 100
        plants = target_le.classes_

        prediction_result = []
        for plant, ratio in zip(plants, success_ratios):
            prediction_result.append({"plant": plant, "success_pct": round(ratio, 2)})

        plt.figure(figsize=(10,6))
        plt.bar([p["plant"] for p in prediction_result], [p["success_pct"] for p in prediction_result],
                color='green', alpha=0.7)
        plt.ylabel("Success Probability (%)")
        plt.title("Plant Success Prediction in Given Environment")
        plt.xticks(rotation=45)
        plt.ylim(0, 100)

        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        graph_filename = f"plant_success_{timestamp}.png"
        graph_path = os.path.join(GRAPH_FOLDER, graph_filename)
        plt.tight_layout()
        plt.savefig(graph_path)
        plt.close()

        graph_url = url_for('static', filename=f"graphs/{graph_filename}")
        flash("AI Plant Success Prediction generated!", "success")

    return render_template('ai_pridiction.html',
                           numeric_cols=numeric_cols,
                           categorical_cols=categorical_cols,
                           prediction_result=prediction_result,
                           graph_url=graph_url)

# -------------------- Chatbot & Contact -------------------- #
@app.route('/chatbot')
def chatbot():
    return render_template('chatbot.html')

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        flash("Thanks for contacting us! We'll get back to you soon.", "success")
        return redirect(url_for('contact'))
    return render_template('contact.html')

# -------------------- Static Graphs -------------------- #
@app.route('/static/graphs/<path:filename>')
def static_graphs(filename):
    return send_from_directory(GRAPH_FOLDER, filename)

# -------------------- Error Handler -------------------- #
@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

# -------------------- Main -------------------- #
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
