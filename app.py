# =========================
# IMPORTS
# =========================
import os, cv2, uuid, json, re, traceback
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from PIL import Image, ImageOps
import pillow_heif
from flask import Flask, request, render_template, jsonify
from inference_sdk import InferenceHTTPClient

# =========================
# HEIC SUPPORT
# =========================
pillow_heif.register_heif_opener()

# =========================
# PATHS
# =========================
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

CLASS_PATH            = os.path.join(MODEL_DIR, "tyre_check_classes.npy")
TYRE_CHECK_MODEL_PATH = os.path.join(MODEL_DIR, "tyre_check_exported")
REGRESSION_MODEL_PATH = os.path.join(MODEL_DIR, "tyre_regression_exported")

# =========================
# CONSTANTS
# =========================
MAX_DEPTH         = 8.0
MIN_DEPTH         = 1.6
IMG_SIZE          = (224, 224)
USABLE_TREAD      = MAX_DEPTH - MIN_DEPTH        # 6.4 mm
TOTAL_KM          = 120000.0
KM_PER_MM         = TOTAL_KM / USABLE_TREAD      # 18,750 km/mm
UNCERTAINTY       = 0.15
DEPTH_HALF_MIN    = 0.30
DEPTH_HALF_MAX    = 0.60
WEAR_SCALE_FACTOR = 87.0 / 80.0                  # 1.0875

# =========================
# LOAD MODELS (once at startup)
# =========================
print("Loading tyre check model...")
tyre_check_model = tf.saved_model.load(TYRE_CHECK_MODEL_PATH)
infer_tyre       = tyre_check_model.signatures["serving_default"]

tyre_classes = np.load(CLASS_PATH, allow_pickle=True).item()
tyre_index   = tyre_classes.get("tyre")
if tyre_index is None:
    raise RuntimeError("❌ 'tyre' class not found in tyre_check_classes.npy")

print("Loading regression model...")
regression_model = tf.saved_model.load(REGRESSION_MODEL_PATH)
infer_regression = regression_model.signatures["serving_default"]
print("All models loaded.")

# =========================
# IMAGE HELPERS
# =========================
def load_and_convert_image(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    img.thumbnail((800, 800))
    img = img.convert("RGB")
    new_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.jpg")
    img.save(new_path, "JPEG", quality=95)
    return cv2.imread(new_path)

def preprocess_for_inference(img):
    img = cv2.resize(img, IMG_SIZE)
    img = effnet_preprocess(img.astype(np.float32))
    return np.expand_dims(img, axis=0)

# =========================
# DYNAMIC DEPTH HALF-RANGE
# =========================
def depth_half_range(depth_mm):
    t   = max(0.0, min(1.0, (depth_mm - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH)))
    raw = DEPTH_HALF_MIN + t * (DEPTH_HALF_MAX - DEPTH_HALF_MIN)
    return round(round(raw / 0.05) * 0.05, 2)

# =========================
# KM + WEAR CALCULATION
# =========================
def compute_tyre_info(depth_mm):
    half       = depth_half_range(depth_mm)
    depth_low  = round(depth_mm - half, 2)
    depth_high = round(min(MAX_DEPTH, depth_mm + half), 2)

    wear_pct = round((MAX_DEPTH - depth_mm) / MAX_DEPTH * 100 * WEAR_SCALE_FACTOR)
    wear_pct = max(0, min(100, wear_pct))

    rem_point = max(0.0, depth_mm   - MIN_DEPTH)
    rem_high  = max(0.0, depth_high - MIN_DEPTH)
    km_low    = max(0, int(rem_point * KM_PER_MM * (1 - UNCERTAINTY)))
    km_high   = max(0, int(rem_high  * KM_PER_MM * (1 + UNCERTAINTY)))

    if depth_mm >= 6.6:
        tyre_class, color = "New",           "green"
        message = "Tyre is in excellent condition. Full life ahead."
    elif depth_mm >= 5.2:
        tyre_class, color = "Light Wear",    "emerald"
        message = "Tyre condition is good. Continue regular checks."
    elif depth_mm >= 3.9:
        tyre_class, color = "Moderate Wear", "yellow"
        message = "Noticeable wear. Monitor every 2,000 km."
    elif depth_mm >= 2.6:
        tyre_class, color = "Advanced Wear", "orange"
        message = "Significantly worn. Plan replacement within 5,000 km."
    else:
        tyre_class, color = "Replace",       "red"
        message = "Below safe limit. Replace immediately — unsafe to drive."

    return {
        "depth":        round(depth_mm, 2),
        "depth_low":    depth_low,
        "depth_high":   depth_high,
        "depth_range":  f"{depth_low}–{depth_high}",
        "wear_pct":     wear_pct,
        "km_low":       km_low,
        "km_high":      km_high,
        "km_range":     f"{km_low:,}–{km_high:,}",
        "class":        tyre_class,
        "color":        color,
        "message":      message,
    }

# =========================
# IMAGE QUALITY SCORES
# =========================
def compute_image_quality(img_bgr):
    """
    Returns three quality metrics from the raw OpenCV image:

    image_quality_pct  — Laplacian variance score (blur detection).
                         Clamped to a practical range [0, 2000] then
                         scaled to 0-100. A sharp tyre photo typically
                         scores > 500 on this metric.

    sharpness_pct      — Mean Sobel gradient magnitude (edge clarity).
                         Clamped to [0, 60] then scaled to 0-100.
                         Complements Laplacian by measuring edge strength
                         rather than frequency variance.

    Both are returned as integers in [0, 100].
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Laplacian variance — measures high-frequency content (blur indicator)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    image_quality_pct = int(min(100, (lap_var / 2000.0) * 100))

    # Sobel gradient magnitude — measures edge sharpness
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mean_grad = np.sqrt(sobelx**2 + sobely**2).mean()
    sharpness_pct = int(min(100, (mean_grad / 60.0) * 100))

    return image_quality_pct, sharpness_pct

# =========================
# MODEL INFERENCE
# =========================
def tyre_verification_model(img_path):
    """
    Returns (is_tyre: bool, detection_pct: int)
    detection_pct = softmax probability of the tyre class × 100
    """
    img          = load_and_convert_image(img_path)
    img_input    = preprocess_for_inference(img)
    input_tensor = tf.constant(img_input)
    preds        = infer_tyre(input_tensor)
    output       = list(preds.values())[0].numpy()

    # Softmax to get per-class probabilities
    softmax_probs   = np.exp(output) / np.sum(np.exp(output), axis=1, keepdims=True)
    tyre_prob       = float(softmax_probs[0][tyre_index])
    detection_pct   = int(round(tyre_prob * 100))

    is_tyre = int(np.argmax(output)) == tyre_index
    return is_tyre, detection_pct

def predict_tread_depth(img_path):
    """
    Returns (depth_mm: float, segmentation_pct: int)
    segmentation_pct = how centered/confident the raw regression output is,
                       mapped from [0,1] output to a proximity-to-midrange score.
                       Values near 0 or 1 (extremes of the normalised range) are
                       less certain; midrange outputs are most reliable.
    """
    img          = load_img(img_path, target_size=IMG_SIZE)
    img          = img_to_array(img)
    img          = effnet_preprocess(img.astype(np.float32))
    img          = np.expand_dims(img, axis=0)
    input_tensor = tf.constant(img)
    preds        = infer_regression(input_tensor)
    output       = list(preds.values())[0].numpy()
    norm_pred    = float(np.clip(output[0][0], 0.0, 1.0))

    depth_mm = norm_pred * USABLE_TREAD + MIN_DEPTH

    # Confidence drops near the extremes of the normalised range (0 or 1).
    # Distance from 0.5 (midrange) is used as an uncertainty proxy.
    # Maps 0.5 distance → 100 %, distance 0 or 1 → ~0 %. Clipped to [50, 99].
    midrange_distance = abs(norm_pred - 0.5)          # 0 (best) … 0.5 (worst)
    raw_conf          = 1.0 - (midrange_distance / 0.5)
    segmentation_pct  = int(np.clip(50 + raw_conf * 49, 50, 99))

    return depth_mm, segmentation_pct

# =========================
# ROBOFLOW OCR CLIENT
# =========================
ocr_client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="FkS7ELAp5mWjShIqPZj3"
)

def run_workflow(image_path):
    return ocr_client.run_workflow(
        workspace_name="shivam-sbx91",
        workflow_id="sidewall-text-extractor",
        images={"image": image_path}
    )

def extract_json(text):
    match = re.search(r'\{.*\}', text, re.DOTALL)
    return match.group(0) if match else text

def parse_result(result):
    try:
        res        = result[0]
        key        = list(res.keys())[0]
        raw_output = res[key]
        data       = json.loads(extract_json(raw_output))

        if data.get("error") == "not_a_sidewall":
            return None

        extractable_fields = [
            "company_name", "model", "tire_size",
            "load_index", "speed_index", "dot_dom",
            "manufacturing_date", "type"
        ]
        if all(data.get(f) in (None, "null", "N/A", "", "none", "None")
               for f in extractable_fields):
            return None

        def val(k):
            v = data.get(k)
            return "N/A" if v in (None, "null", "", "none", "None") else str(v)

        return {
            "company_name":       val("company_name"),
            "model":              val("model"),
            "tire_size":          val("tire_size"),
            "load_index":         val("load_index"),
            "max_load_kg":        val("max_load_kg"),
            "speed_index":        val("speed_index"),
            "max_speed_kmh":      val("max_speed_kmh"),
            "dot_dom":            val("dot_dom"),
            "manufacturing_date": val("manufacturing_date"),
            "manufacturer":       val("manufacturer"),
            "type":               val("type"),
        }
    except Exception as e:
        print(f"Parse error: {e}")
        return None

# =========================
# FLASK APP
# =========================
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

@app.route("/", methods=["GET", "POST"])
def index():
    error = sw_error = r = result = None

    if request.method == "POST":
        form_type = request.form.get("form_type")
        print(f"[POST] form_type={form_type}", flush=True)

        # ── SIDEWALL OCR ──
        if form_type == "sidewall":
            file = request.files.get("file")
            if not file or file.filename == "":
                sw_error = "No image uploaded"
                return render_template("index.html", r=None, error=None,
                                       result=None, sw_error=sw_error)

            path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.jpg")
            file.save(path)

            try:
                wf_result = run_workflow(path)
                result    = parse_result(wf_result)
            except Exception as e:
                print(f"[SIDEWALL ERROR] {traceback.format_exc()}", flush=True)
                sw_error = f"Error: {str(e)}"
                return render_template("index.html", r=None, error=None,
                                       result=None, sw_error=sw_error)

            if result is None:
                sw_error = "Image is not a tyre sidewall"
                return render_template("index.html", r=None, error=None,
                                       result=None, sw_error=sw_error)

            return render_template("index.html", r=None, error=None,
                                   result=result, sw_error=None)

        # ── TREAD DEPTH ──
        else:
            f = request.files.get("fileGallery") or request.files.get("fileCamera")
            if not f or f.filename == "":
                error = "No image uploaded"
                return render_template("index.html", r=None, error=error,
                                       result=None, sw_error=None)

            path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.jpg")
            f.save(path)

            # ── Tyre verification (also gives detection confidence) ──
            try:
                is_tyre, detection_pct = tyre_verification_model(path)
            except Exception:
                print(f"[TREAD ERROR] {traceback.format_exc()}", flush=True)
                error = "Invalid image"
                return render_template("index.html", r=None, error=error,
                                       result=None, sw_error=None)

            if not is_tyre:
                error = "Uploaded image is NOT a tyre"
                return render_template("index.html", r=None, error=error,
                                       result=None, sw_error=None)

            # ── Image quality scores (uses the saved file) ──
            try:
                raw_bgr = cv2.imread(path)
                if raw_bgr is not None:
                    image_quality_pct, sharpness_pct = compute_image_quality(raw_bgr)
                else:
                    image_quality_pct, sharpness_pct = 70, 70
            except Exception:
                image_quality_pct, sharpness_pct = 70, 70

            # ── Depth prediction (also gives segmentation confidence) ──
            try:
                depth, segmentation_pct = predict_tread_depth(path)
            except Exception:
                print(f"[TREAD DEPTH ERROR] {traceback.format_exc()}", flush=True)
                error = "Prediction failed"
                return render_template("index.html", r=None, error=error,
                                       result=None, sw_error=None)

            depth = min(MAX_DEPTH, depth)
            info  = compute_tyre_info(depth)

            print(f"\n📸 Filename        : {f.filename}")
            print(f"   Predicted depth : {info['depth']:.2f} mm")
            print(f"   Depth range     : {info['depth_range']}")
            print(f"   Wear            : {info['wear_pct']}%")
            print(f"   KM remaining    : {info['km_range']}")
            print(f"   Class           : {info['class']}")
            print(f"   Detection       : {detection_pct}%")
            print(f"   Image quality   : {image_quality_pct}%")
            print(f"   Segmentation    : {segmentation_pct}%")
            print(f"   Sharpness       : {sharpness_pct}%")

            r = {
                "class":              info["class"],
                "color":              info["color"],
                "message":            info["message"],
                "depth":              info["depth"],
                "depth_range":        info["depth_range"],
                "wear_percent":       info["wear_pct"],
                "life":               info["km_range"],
                "km_low":             info["km_low"],
                "km_high":            info["km_high"],
                # ── Confidence details ──
                "predicted_depth":    f"{info['depth']:.2f}",
                "detection_pct":      detection_pct,
                "image_quality_pct":  image_quality_pct,
                "segmentation_pct":   segmentation_pct,
                "sharpness_pct":      sharpness_pct,
            }
            return render_template("index.html", r=r, error=None,
                                   result=None, sw_error=None)

    return render_template("index.html", r=None, error=None,
                           result=None, sw_error=None)

@app.route("/api/ocr", methods=["POST"])
def api_ocr():
    try:
        file   = request.files["file"]
        path   = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.jpg")
        file.save(path)
        output = parse_result(run_workflow(path))
        return jsonify({"status": "success", "data": output})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# =========================
# ENTRYPOINT
# =========================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)