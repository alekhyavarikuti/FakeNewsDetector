from flask import Flask, render_template, request, redirect, url_for, session
import pickle
import pandas as pd

app = Flask(__name__)
app.secret_key = "fake_news_secret"

model = pickle.load(
    open("fake_news_model.pkl", "rb")
)

vectorizer = pickle.load(
    open("vectorizer.pkl", "rb")
)

@app.route("/")
def login():

    return render_template(
        "login.html"
    )
@app.route("/signup")
def signup():

    return render_template(
        "signup.html"
    )
@app.route("/login", methods=["POST"])
def login_user():

    username = request.form["username"]

    password = request.form["password"]

    users = pd.read_csv("users.csv")

    user_found = users[
        (users["username"] == username)
        &
        (users["password"] == password)
    ]

    if not user_found.empty:

        session["user"] = username

        return redirect(
            url_for("dashboard")
        )

    return "Invalid Login"
@app.route("/register", methods=["POST"])
def register():

    username = request.form["username"]

    password = request.form["password"]

    new_user = pd.DataFrame({
        "username":[username],
        "password":[password]
    })

    new_user.to_csv(
        "users.csv",
        mode="a",
        header=False,
        index=False
    )

    return redirect(
        url_for("login")
    )
@app.route("/dashboard")
def dashboard():

    if "user" not in session:

        return redirect(
            url_for("login")
        )

    return render_template(
        "dashboard.html",
        username=session["user"]
    )
@app.route("/predict", methods=["POST"])
def predict():

    news = request.form["news"]

    news_vector = vectorizer.transform([news])

    prediction = model.predict(news_vector)

    if prediction[0] == 1:
        result = "REAL NEWS ✅"
    else:
        result = "FAKE NEWS ❌"
    history = pd.DataFrame({
    "username": [session["user"]],
    "news": [news],
    "result": [result]
})

    history.to_csv(
    "history.csv",
    mode="a",
    header=False,
    index=False
)  

    return render_template(
        "result.html",
        prediction=result
    )
@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("login")
    )

if __name__ == "__main__":
    app.run(debug=True)