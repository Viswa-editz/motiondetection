from flask import Flask, render_template, request, redirect, url_for, session
import json
import os
import subprocess

app = Flask(__name__)
app.secret_key = "secret_key_123"

USER_DB = "users.json"

# Load users from JSON
def load_users():
    if not os.path.exists(USER_DB):
        return {}
    with open(USER_DB, "r") as f:
        return json.load(f)

# Save users to JSON
def save_users(users):
    with open(USER_DB, "w") as f:
        json.dump(users, f, indent=4)

@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        users = load_users()

        if username in users and users[username]['password'] == password:
            session['username'] = username
            return redirect(url_for('start_yolo'))
        else:
            return render_template('login.html', error="Invalid username or password")

    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        users = load_users()

        if username in users:
            return render_template('register.html', error="Username already exists!")

        users[username] = {'password': password}
        save_users(users)
        return redirect(url_for('login'))

    return render_template('register.html')

@app.route('/start')
def start_yolo():
    if 'username' not in session:
        return redirect(url_for('login'))

    # Run YOLO detection (main.py)
    subprocess.Popen(['python', 'main.py'])
    return "YOLO Detection started! You can close this window."

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

if __name__ == "__main__":
    app.run(debug=True)
