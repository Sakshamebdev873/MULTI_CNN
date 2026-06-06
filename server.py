"""
Chest X-Ray Diagnosis Server
-----------------------------
Run:
    pip install flask tensorflow pillow numpy
    python server.py
Then open http://localhost:5000 in your browser.

Put your trained model file next to this script (or change MODEL_PATH).
"""

import io
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.densenet import preprocess_input

# ==========================================
# CONFIG
# ==========================================
MODEL_PATH = "chest_xray_densenet.keras"   # or "best_model.keras"
IMG_SIZE = (224, 224)
THRESHOLD = 0.5

LABELS = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule',
          'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema',
          'Fibrosis', 'Pleural_Thickening', 'Hernia']

# ==========================================
# LOAD MODEL
# compile=False avoids needing the custom weighted_loss for inference.
# ==========================================
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Model loaded.")

# ==========================================
# QUALITY / CONTEXT GATE  (same logic as training script)
# Operates on a 0..1 RGB array.
# ==========================================
def validate_image_quality(img_array):
    if np.std(img_array) < 0.02:
        return False, "Image is too blank or lacks detail. Please upload a clear X-Ray."
    mean_brightness = np.mean(img_array)
    if mean_brightness < 0.05:
        return False, "Image is pitch black or severely underexposed."
    if mean_brightness > 0.95:
        return False, "Image is completely washed out or overexposed."
    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
    color_diff = np.mean(np.abs(r - g)) + np.mean(np.abs(g - b))
    if color_diff > 0.05:
        return False, "This appears to be a regular color photo, not an X-Ray. Please upload a valid Chest X-Ray."
    if np.var(np.diff(img_array, axis=1)) < 0.001:
        return False, "Image is too blurry or vague to diagnose reliably."
    return True, "Image looks valid."

# ==========================================
# PREDICTION
# ==========================================
def run_prediction(pil_image):
    pil_image = pil_image.convert("RGB").resize(IMG_SIZE)
    raw = np.asarray(pil_image, dtype="float32")        # 0..255
    raw_01 = raw / 255.0                                # 0..1 for the gate

    ok, msg = validate_image_quality(raw_01)
    if not ok:
        return {"error": msg}

    x = preprocess_input(np.expand_dims(raw, axis=0))   # densenet preprocessing
    probs = model.predict(x, verbose=0)[0]

    ranked = sorted(zip(LABELS, probs), key=lambda t: t[1], reverse=True)
    findings = [{"disease": lab, "prob": round(float(p), 3)}
                for lab, p in ranked if p >= THRESHOLD]

    return {
        "top_findings": findings if findings else [{"disease": "No finding above threshold", "prob": 0.0}],
        "all_scores": [{"disease": lab, "prob": round(float(p), 3)} for lab, p in ranked],
    }

# ==========================================
# FLASK APP
# ==========================================
app = Flask(__name__)

PAGE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Chest X-Ray Diagnosis</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 720px; margin: 40px auto; padding: 0 16px; color:#1a1a1a; }
    h1 { font-size: 22px; }
    .card { border: 1px solid #ddd; border-radius: 10px; padding: 20px; margin-top: 16px; }
    #preview { max-width: 100%; max-height: 360px; border-radius: 8px; display:none; margin-top: 12px; }
    button { background:#2563eb; color:#fff; border:0; padding:10px 18px; border-radius:8px; font-size:15px; cursor:pointer; }
    button:disabled { background:#9ca3af; cursor:not-allowed; }
    .bar-row { display:flex; align-items:center; gap:10px; margin:6px 0; font-size:14px; }
    .bar-row .name { width:150px; }
    .bar { flex:1; background:#eee; border-radius:6px; height:14px; overflow:hidden; }
    .bar > span { display:block; height:100%; background:#2563eb; }
    .pct { width:48px; text-align:right; }
    .err { color:#b91c1c; font-weight:600; }
    .top { font-weight:600; margin:4px 0; }
    .note { color:#666; font-size:13px; margin-top:20px; }
  </style>
</head>
<body>
  <h1>Chest X-Ray Diagnosis</h1>
  <div class="card">
    <input type="file" id="file" accept="image/*">
    <img id="preview">
    <div style="margin-top:14px;"><button id="go" disabled>Analyze</button></div>
  </div>
  <div class="card" id="result" style="display:none;"></div>
  <p class="note">For learning/demonstration only. Not a medical device and not for clinical use.</p>

<script>
const fileInput = document.getElementById('file');
const preview = document.getElementById('preview');
const go = document.getElementById('go');
const result = document.getElementById('result');
let selected = null;

fileInput.onchange = e => {
  selected = e.target.files[0];
  if (selected) {
    preview.src = URL.createObjectURL(selected);
    preview.style.display = 'block';
    go.disabled = false;
    result.style.display = 'none';
  }
};

go.onclick = async () => {
  if (!selected) return;
  go.disabled = true; go.textContent = 'Analyzing...';
  const fd = new FormData();
  fd.append('image', selected);
  try {
    const r = await fetch('/predict', { method: 'POST', body: fd });
    const data = await r.json();
    render(data);
  } catch (err) {
    result.innerHTML = '<span class="err">Request failed: ' + err + '</span>';
    result.style.display = 'block';
  }
  go.disabled = false; go.textContent = 'Analyze';
};

function render(data) {
  result.style.display = 'block';
  if (data.error) {
    result.innerHTML = '<span class="err">' + data.error + '</span>';
    return;
  }
  let html = '<div class="top">Top findings:</div>';
  data.top_findings.forEach(f => {
    html += '<div>' + f.disease + ' &mdash; ' + (f.prob*100).toFixed(1) + '%</div>';
  });
  html += '<div class="top" style="margin-top:16px;">All scores:</div>';
  data.all_scores.forEach(s => {
    const pct = (s.prob*100).toFixed(1);
    html += '<div class="bar-row"><span class="name">'+s.disease+'</span>'
         +  '<span class="bar"><span style="width:'+pct+'%"></span></span>'
         +  '<span class="pct">'+pct+'%</span></div>';
  });
  result.innerHTML = html;
}
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(PAGE)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400
    file = request.files["image"]
    try:
        img = Image.open(io.BytesIO(file.read()))
    except Exception:
        return jsonify({"error": "Could not read the uploaded file as an image."}), 400
    return jsonify(run_prediction(img))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)