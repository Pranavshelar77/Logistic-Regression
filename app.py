import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template_string, request

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
model = joblib.load(os.path.join(BASE, "logistic_regression.pkl"))

# If you scaled the data in training, put your saved scaler.pkl next to app.py
SCALER_PATH = os.path.join(BASE, "scaler.pkl")
scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None

# Category codes ASSUME LabelEncoder (alphabetical). Check against your notebook.
CHOICES = {
    "gender": {"Female": 0, "Male": 1, "Other": 2},
    "education_level": {"Graduate": 0, "High school": 1, "No formal": 2, "Postgraduate": 3},
    "employment_status": {"Employed": 0, "Retired": 1, "Student": 2, "Unemployed": 3},
    "family_history_diabetes": {"No": 0, "Yes": 1},
    "diabetes_stage": {"Gestational": 0, "No diabetes": 1, "Pre-diabetes": 2, "Type 1": 3, "Type 2": 4},
}

# name: (label, min, max, example)
NUMBERS = {
    "age": ("Age (years)", 1, 120, 45),
    "physical_activity_minutes_per_week": ("Activity (minutes per week)", 0, 2000, 120),
    "bmi": ("BMI", 10, 70, 26),
    "waist_to_hip_ratio": ("Waist-to-hip ratio", 0.5, 1.5, 0.86),
    "systolic_bp": ("Systolic BP (mmHg)", 70, 250, 118),
    "cholesterol_total": ("Total cholesterol (mg/dL)", 80, 400, 185),
    "hdl_cholesterol": ("HDL (mg/dL)", 15, 120, 52),
    "ldl_cholesterol": ("LDL (mg/dL)", 30, 300, 105),
    "triglycerides": ("Triglycerides (mg/dL)", 30, 600, 125),
    "glucose_fasting": ("Fasting glucose (mg/dL)", 50, 400, 100),
    "glucose_postprandial": ("After-meal glucose (mg/dL)", 60, 500, 140),
    "insulin_level": ("Insulin (µU/mL)", 0, 300, 9),
    "hba1c": ("HbA1c (%)", 3, 15, 5.6),
    "diabetes_risk_score": ("Diabetes risk score", 0, 100, 30),
}


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>diabetes-health-indicators</title>
<link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;600;800&display=swap" rel="stylesheet">
<style>
:root{--ink:#0b3b4a;--teal:#007f86;--mint:#dff4f1;--white:#fff;--red:#d7263d}
*{box-sizing:border-box;margin:0}
html{scroll-behavior:smooth}
body{font-family:Figtree,system-ui,sans-serif;background:var(--white);color:var(--ink);line-height:1.6}
nav{position:sticky;top:0;z-index:5;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;padding:14px 6vw;background:var(--white);border-bottom:3px solid var(--teal)}
nav b::before{content:"✚ ";color:var(--red)}
nav a{color:var(--ink);text-decoration:none;margin-left:20px;background:linear-gradient(var(--red),var(--red)) 0 100%/0 2px no-repeat;transition:background-size .3s}
nav a:hover{background-size:100% 2px}
header{min-height:88vh;display:flex;flex-direction:column;justify-content:center;padding:40px 6vw;background:radial-gradient(circle at var(--x,70%) var(--y,30%),#b9e8e3,var(--mint) 45%)}
h1{font-size:clamp(2rem,6vw,4.6rem);line-height:1.1;font-weight:800;overflow-wrap:anywhere}
header p{max-width:52ch;margin:18px 0 28px;font-size:1.15rem}
.btn{display:inline-block;align-self:flex-start;border:0;border-radius:40px;padding:14px 30px;background:var(--teal);color:var(--white);font:600 1rem Figtree,sans-serif;text-decoration:none;cursor:pointer;transition:transform .2s,box-shadow .2s}
.btn:hover{transform:translateY(-3px);box-shadow:0 10px 22px #007f8655}
svg{width:100%;height:120px;margin-top:40px}
path{fill:none;stroke:var(--red);stroke-width:3;stroke-dasharray:1000;animation:beat 3.5s linear infinite}
@keyframes beat{from{stroke-dashoffset:1000}to{stroke-dashoffset:-1000}}
section{padding:70px 6vw;max-width:1100px;margin:auto}
h2{font-size:2rem;margin-bottom:20px}
fieldset{border:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin-bottom:28px}
legend{font-weight:800;font-size:1.2rem;margin-bottom:12px}
label{display:flex;flex-direction:column;gap:6px;padding:12px;border:2px solid var(--mint);border-radius:12px;font-weight:600;transition:border-color .2s,transform .2s,background .2s}
label:hover,label:focus-within{border-color:var(--teal);background:#f3fbfa;transform:translateY(-3px)}
input,select{font:inherit;padding:8px;border:1px solid #9bc;border-radius:8px;width:100%;background:var(--white);color:var(--ink)}
#result{margin-top:24px;padding:24px;border-left:8px solid var(--teal);background:var(--mint);border-radius:8px;display:none}
#result.high{border-color:var(--red);background:#fdecee}
#bar{height:14px;width:0;background:currentColor;border-radius:9px;transition:width 1s}
footer{background:var(--ink);color:var(--white);padding:30px 6vw}
#cursor{position:fixed;left:0;top:0;width:34px;height:34px;margin:-17px;border:2px solid var(--teal);border-radius:50%;pointer-events:none;z-index:9;opacity:0;transition:transform .08s,width .2s,height .2s,margin .2s,background .2s}
#cursor.on{width:56px;height:56px;margin:-28px;background:#007f8622}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}html{scroll-behavior:auto}#cursor{display:none}}
</style>
</head>
<body>
<div id="cursor"></div>
<nav><b>diabetes-health-indicators</b><span><a href="#home">Home</a><a href="#check">Health check</a></span></nav>
<header id="home">
  <h1>Welcome diabetes-health-indicators</h1>
  <p>Enter your health readings and see what our logistic regression model estimates.</p>
  <a class="btn" href="#check">Start health check</a>
  <svg viewBox="0 0 800 100" preserveAspectRatio="none" aria-hidden="true"><path pathLength="1000" d="M0 60H180l20-12 18 12h40l14 20 22-70 22 85 16-35h60l25-18 25 18H800"/></svg>
</header>
<section id="check">
  <h2>Patient health check</h2>
  <form id="form">
    <fieldset><legend>About you</legend>
    {% for name, options in choices.items() %}
      <label>{{ name.replace('_', ' ').capitalize() }}
        <select name="{{ name }}" required><option value="">Choose one</option>{% for o in options %}<option>{{ o }}</option>{% endfor %}</select>
      </label>
    {% endfor %}
    </fieldset>
    <fieldset><legend>Vitals and lab results</legend>
    {% for name, (label, low, high, example) in numbers.items() %}
      <label>{{ label }}
        <input type="number" step="any" name="{{ name }}" min="{{ low }}" max="{{ high }}" placeholder="e.g. {{ example }}" required>
      </label>
    {% endfor %}
    </fieldset>
    <button class="btn">Get result</button>
  </form>
  <div id="result" role="status"><h3 id="title"></h3><p id="text"></p><div id="bar"></div></div>
</section>
<footer>For learning purposes only. This is not a medical diagnosis; please see a doctor about your health.</footer>
<script>
const $ = id => document.getElementById(id);
addEventListener('mousemove', e => {
  if (!matchMedia('(pointer:fine)').matches) return;
  $('cursor').style.opacity = 1;
  $('cursor').style.transform = `translate(${e.clientX}px,${e.clientY}px)`;
  $('cursor').classList.toggle('on', !!e.target.closest('a,button,label'));
  const h = $('home').getBoundingClientRect();
  $('home').style.setProperty('--x', e.clientX - h.left + 'px');
  $('home').style.setProperty('--y', e.clientY - h.top + 'px');
});
$('form').addEventListener('submit', async e => {
  e.preventDefault();
  let d;
  try {
    const r = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(Object.fromEntries(new FormData(e.target)))});
    d = await r.json();
  } catch { d = {error:'Could not reach the server. Check that app.py is running.'}; }
  $('result').style.display = 'block';
  $('result').className = d.positive ? 'high' : '';
  $('title').textContent = d.error ? 'Check your entries' : d.positive ? 'Model result: diabetes indicated' : 'Model result: diabetes not indicated';
  $('text').textContent = d.error || `Estimated probability: ${d.probability}%`;
  $('bar').style.width = (d.probability || 0) + '%';
  $('result').scrollIntoView({block:'nearest'});
});
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(PAGE, choices=CHOICES, numbers=NUMBERS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    row = {}
    for name in model.feature_names_in_:
        try:
            if name in CHOICES:
                row[name] = CHOICES[name][data[name]]
            else:
                label, low, high, _ = NUMBERS[name]
                row[name] = float(data[name])
                if not low <= row[name] <= high:
                    return jsonify(error=f"{label} must be between {low} and {high}."), 400
        except (KeyError, TypeError, ValueError):
            return jsonify(error=f"Please fill in {name.replace('_', ' ')}."), 400

    X = pd.DataFrame([row], columns=model.feature_names_in_)
    if scaler is not None:
        X = pd.DataFrame(scaler.transform(X), columns=X.columns)
    prob = float(model.predict_proba(X)[0][1])
    return jsonify(positive=bool(model.predict(X)[0] == 1), probability=round(prob * 100, 1))


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
