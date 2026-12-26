from flask import Flask, render_template, request, redirect, url_for, session, flash
import sqlite3
import os

from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename


app = Flask(__name__)

app.secret_key = "smart_crop_disease_secret_key"


# ================= UPLOAD SETTINGS =================

UPLOAD_FOLDER = "static/uploads"

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp"
}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# Create upload folder automatically
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ================= DATABASE =================

def get_db():

    conn = sqlite3.connect("users.db")

    conn.row_factory = sqlite3.Row

    return conn


def create_database():

    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    conn.commit()

    conn.close()


# ================= HOME =================

@app.route("/")
def home():

    return render_template("index.html")


# ================= CONTACT =================

@app.route("/contact")
def contact():

    return render_template("contact.html")


# ================= REGISTER =================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form["name"].strip()

        email = request.form["email"].strip().lower()

        password = request.form["password"]

        confirm_password = request.form["confirm_password"]


        if password != confirm_password:

            flash("Passwords do not match!")

            return redirect(url_for("register"))


        if len(password) < 6:

            flash("Password must contain at least 6 characters!")

            return redirect(url_for("register"))


        conn = get_db()


        existing_user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()


        if existing_user:

            conn.close()

            flash("An account with this email already exists!")

            return redirect(url_for("register"))


        hashed_password = generate_password_hash(password)


        conn.execute(
            """
            INSERT INTO users
            (name, email, password)
            VALUES (?, ?, ?)
            """,
            (name, email, hashed_password)
        )


        conn.commit()

        conn.close()


        flash("Registration successful! Please login.")

        return redirect(url_for("login"))


    return render_template("register.html")


# ================= LOGIN =================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form["email"].strip().lower()

        password = request.form["password"]


        conn = get_db()


        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()


        conn.close()


        if user and check_password_hash(
            user["password"],
            password
        ):

            session["user_id"] = user["id"]

            session["user_name"] = user["name"]

            session["user_email"] = user["email"]


            return redirect(url_for("dashboard"))


        else:

            flash("Invalid email or password!")

            return redirect(url_for("login"))


    return render_template("login.html")


# ================= DASHBOARD =================

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:

        return redirect(url_for("login"))


    return render_template(
        "dashboard.html",
        name=session["user_name"],
        email=session["user_email"]
    )


# ================= DISEASE DETECTION PAGE =================

@app.route("/detect")
def detect():

    if "user_id" not in session:

        return redirect(url_for("login"))


    return render_template("detect.html")


# ================= IMAGE UPLOAD =================

@app.route("/upload", methods=["POST"])
def upload():

    if "user_id" not in session:

        return redirect(url_for("login"))


    if "leaf_image" not in request.files:

        flash("Please select a leaf image.")

        return redirect(url_for("detect"))


    file = request.files["leaf_image"]


    if file.filename == "":

        flash("Please select a leaf image.")

        return redirect(url_for("detect"))


    if not allowed_file(file.filename):

        flash(
            "Only JPG, JPEG, PNG and WEBP images are allowed."
        )

        return redirect(url_for("detect"))


    filename = secure_filename(file.filename)


    # Add user ID to filename
    filename = (
        str(session["user_id"])
        + "_"
        + filename
    )


    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )


    file.save(filepath)


    return render_template(
        "result.html",
        image_path=url_for(
            "static",
            filename="uploads/" + filename
        )
    )


# ================= LOGOUT =================

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out successfully.")

    return redirect(url_for("login"))


# ================= START APPLICATION =================

if __name__ == "__main__":

    create_database()

    app.run(debug=True)