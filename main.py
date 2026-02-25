from flask import Flask, render_template, request, redirect, session, jsonify, url_for, flash
from flask_mysqldb import MySQL
from werkzeug.security import check_password_hash, generate_password_hash
from flask_mail import Mail, Message
from datetime import datetime, timedelta
from apscheduler.schedulers.background import BackgroundScheduler
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights
from PIL import Image
from io import BytesIO
import hashlib, random, secrets, base64, numpy as np, torch, torch.nn as nn, joblib, librosa, json, os, cv2
from collections import deque, Counter

# ============================================================
# =============== FLASK & DATABASE CONFIG ==================
# ============================================================
app = Flask(__name__)
app.secret_key = "super_secure_secret_key"
# Database Config
app.config["MYSQL_HOST"] = "localhost"
app.config["MYSQL_USER"] = "root"
app.config["MYSQL_PASSWORD"] = "Divya@1611"
app.config["MYSQL_DB"] = "healthcare"
app.config["MYSQL_CURSORCLASS"] = "DictCursor"
mysql = MySQL(app)
# Mail Config
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 465
app.config['MAIL_USE_SSL'] = True
app.config['MAIL_USERNAME'] = '175divya@gmail.com'
app.config['MAIL_PASSWORD'] = 'dqks nqcz ljil mlpd'
app.config['MAIL_DEFAULT_SENDER'] = '175divya@gmail.com'
mail = Mail(app)
# Scheduler Config
scheduler = BackgroundScheduler()
scheduler.start()

# ============================================================
# =============== ML MODELS INITIALIZATION ================
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Emotion labels (7 emotions from ResNet18)
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprised"]
EMOTION_STRESS_WEIGHT = {"Angry": 1.0, "Fear": 1.0, "Sad": 0.8, "Surprised": 0.6, "Disgust": 0.7, "Neutral": 0.2, "Happy": 0.0}
VOICE_EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]

VOICE_STRESS_MAP = {
    "angry": 90,
    "fear": 85,
    "sad": 65,
    "disgust": 60,
    "neutral": 20,
    "happy": 5
}
AUDIO_BUFFER = deque(maxlen=20)   # ~2–3 sec audio
VOICE_STRESS_HISTORY = deque(maxlen=30)   # ~1.5–2 seconds audio

def load_facial_emotion_model():
    try:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 7)

        state = torch.load(
            "Facial-Expression-Recognition/resnet18_fer_best.pth",
            map_location=DEVICE
        )

        model.load_state_dict(state, strict=False)
        model.to(DEVICE)
        model.eval()
        return model
    except Exception as e:
        print(f"[ERROR] Facial model: {e}")
        return None

def load_voice_stress_model():
    """Load voice stress detection model (SVM)"""
    try:
        return joblib.load("model/voice_stress_model.pkl"), joblib.load("model/voice_stress_scaler.pkl")
    except Exception as e:
        print(f"[ERROR] Voice model: {e}")
        return None, None

def load_text_sentiment_model():
    """Load text sentiment analysis model"""
    try:
        model = joblib.load("model/text_stress_model.pkl")
        vectorizer = joblib.load("model/tfidf_vectorizer.pkl")
        return model, vectorizer
    except Exception as e:
        print(f"[ERROR] Text model: {e}")
        return None, None

facial_model = load_facial_emotion_model()
voice_model, voice_scaler = load_voice_stress_model()
text_model, text_vectorizer = load_text_sentiment_model()

print("[MODELS] Facial:", "✓" if facial_model else "✗")
print("[MODELS] Voice:", "✓" if voice_model else "✗")
print("[MODELS] Text:", "✓" if text_model else "✗")

FACIAL_SESSIONS = {}  # Session storage for ongoing facial expression sessions
# Intervention resources by stress level
INTERVENTIONS = {
    'low': {
        'en': {
            'youtube_guided': 'https://www.youtube.com/embed/zO0-JBO4c2M',
            'youtube_url': 'https://www.youtube.com/watch?v=zO0-JBO4c2M',
            'spotify': 'https://open.spotify.com/embed/playlist/37i9dQZF1DWZd79rJ6a7lp?utm_source=generator',
            'title': 'Relaxation & Mindfulness (10-Hour Meditation)'
        },
        'hi': {
            'youtube_guided': 'https://www.youtube.com/embed/zO0-JBO4c2M',
            'youtube_url': 'https://www.youtube.com/watch?v=zO0-JBO4c2M',
            'spotify': 'https://open.spotify.com/embed/playlist/37i9dQZF1DWZd79rJ6a7lp?utm_source=generator',
            'title': 'विश्राम और सचेतनता (10 घंटे का ध्यान)'
        },
        'ta': {
            'youtube_guided': 'https://www.youtube.com/embed/zO0-JBO4c2M',
            'youtube_url': 'https://www.youtube.com/watch?v=zO0-JBO4c2M',
            'spotify': 'https://open.spotify.com/embed/playlist/37i9dQZF1DWZd79rJ6a7lp?utm_source=generator',
            'title': 'தளர்வு மற்றும் சிந்தனை (10 மணிநேர தியானம்)'
        }
    },

    'moderate': {
        'en': {
            'youtube_guided': 'https://www.youtube.com/embed/jplxiuzErvs',
            'youtube_url': 'https://www.youtube.com/watch?v=jplxiuzErvs',
            'spotify': 'https://open.spotify.com/embed/playlist/37i9dQZF1DXdPuBXT1nwqK?utm_source=generator',
            'title': 'Guided Meditation for Stress Relief'
        },
        'hi': {
            'youtube_guided': 'https://www.youtube.com/embed/jplxiuzErvs',
            'youtube_url': 'https://www.youtube.com/watch?v=jplxiuzErvs',
            'spotify': 'https://open.spotify.com/embed/playlist/37i9dQZF1DXdPuBXT1nwqK?utm_source=generator',
            'title': 'तनाव राहत के लिए गाइडेड मेडिटेशन'
        },
        'ta': {
            'youtube_guided': 'https://www.youtube.com/embed/jplxiuzErvs',
            'youtube_url': 'https://www.youtube.com/watch?v=jplxiuzErvs',
            'spotify': 'https://open.spotify.com/embed/playlist/37i9dQZF1DXdPuBXT1nwqK?utm_source=generator',
            'title': 'மன அழுத்த நிவாரணத்திற்கான வழிகாட்டிய தியானம்'
        }
    },

    'high': {
        'en': {
            'youtube_guided': 'https://www.youtube.com/embed/videoseries?list=PLrAXtmRdnEQxC6qCkCmZJLdnOjFkWDXLI',
            'youtube_url': 'https://www.youtube.com/playlist?list=PLrAXtmRdnEQxC6qCkCmZJLdnOjFkWDXLI',
            'spotify': 'https://open.spotify.com/embed/playlist/37i9dQZF1DWSJHnPb02QRn',
            'title': 'Comprehensive Stress Relief Program'
        },
        'hi': {
            'youtube_guided': 'https://www.youtube.com/embed/videoseries?list=PLrAXtmRdnEQxC6qCkCmZJLdnOjFkWDXLI',
            'youtube_url': 'https://www.youtube.com/playlist?list=PLrAXtmRdnEQxC6qCkCmZJLdnOjFkWDXLI',
            'spotify': 'https://open.spotify.com/embed/playlist/37i9dQZF1DWSJHnPb02QRn',
            'title': 'व्यापक तनाव राहत कार्यक्रम'
        },
        'ta': {
            'youtube_guided': 'https://www.youtube.com/embed/videoseries?list=PLrAXtmRdnEQxC6qCkCmZJLdnOjFkWDXLI',
            'youtube_url': 'https://www.youtube.com/playlist?list=PLrAXtmRdnEQxC6qCkCmZJLdnOjFkWDXLI',
            'spotify': 'https://open.spotify.com/embed/playlist/37i9dQZF1DWSJHnPb02QRn',
            'title': 'முழுமையான மன அழுத்த நிவாரண திட்டம்'
        }
    }
}
# ============================================================
# =============== IMAGE & AUDIO PREPROCESSING ==============
# ============================================================

def detect_face_in_image(image_data):
    """Detect if face exists in image using Haar Cascade"""
    try:
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        image_pil = Image.open(BytesIO(image_bytes)).convert('RGB')
        image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return len(faces) > 0
    except Exception as e:
        print(f"[Face detection error] {e}")
        return False

def preprocess_image(image_data):
    """Convert base64 image to tensor for ResNet18 inference"""
    try:
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        img_bytes = base64.b64decode(image_data)
        img = Image.open(BytesIO(img_bytes)).convert('RGB')
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        return transform(img).unsqueeze(0).to(DEVICE)
    except Exception as e:
        print(f"[Image preprocessing error] {e}")
        return None

def extract_voice_features(audio_int16, sample_rate):
    audio_float = audio_int16.astype(np.float32)/32768.0
    audio_float = np.clip(audio_float, -1, 1)

    if sample_rate != 16000:
        audio_float = librosa.resample(audio_float, orig_sr=sample_rate, target_sr=16000)
        sample_rate = 16000

    if len(audio_float) < sample_rate*0.3:
        return None

    mfcc = librosa.feature.mfcc(y=audio_float, sr=sample_rate, n_mfcc=40)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    zcr = librosa.feature.zero_crossing_rate(audio_float)
    centroid = librosa.feature.spectral_centroid(y=audio_float, sr=sample_rate)

    feats = np.hstack([
        np.mean(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.mean(delta2, axis=1),
        np.mean(zcr, axis=1),
        np.mean(centroid, axis=1)
    ])

    return feats

def calculate_acoustic_stress(audio_float, sr):
    """
    Acoustic stress from pitch stability, energy variation, spectral entropy, and voicing.
    Produces 0-100 realistic range based on stress indicators.
    """
    try:
        scores = []
        # ---- 1. Pitch stability (lower stability = higher stress) ----
        try:
            f0 = librosa.yin(audio_float, fmin=60, fmax=400, sr=sr)
            f0_voiced = f0[f0 > 0]
            
            if len(f0_voiced) > 5:
                # Coefficient of variation of pitch (normalized std dev)
                pitch_cv = np.std(f0_voiced) / (np.mean(f0_voiced) + 1e-6)
                # Map to 0-100: high CV (instability) = high stress
                # Typical relaxed speech: CV ~0.05-0.15, Stressed: ~0.2-0.4
                pitch_stress = min(100, max(0, np.clip(pitch_cv * 200, 0, 100)))
                scores.append(pitch_stress)
                print(f"[Acoustic] Pitch stab: CV={pitch_cv:.3f} → stress={pitch_stress:.0f}")
            else:
                scores.append(25)  # Neutral default
        except Exception as e:
            print(f"[Acoustic pitch error] {e}")
            scores.append(25)
        # ---- 2. Energy variation (jitter/tremor) ----
        try:
            rms = librosa.feature.rms(y=audio_float)[0]
            if len(rms) > 2:
                rms_cv = np.std(rms) / (np.mean(rms) + 1e-6)
                # Relaxed: CV ~0.3-0.5, Stressed: ~0.7-1.5
                energy_stress = min(100, max(0, np.clip(rms_cv * 80, 0, 100)))
                scores.append(energy_stress)
                print(f"[Acoustic] Energy var: CV={rms_cv:.3f} → stress={energy_stress:.0f}")
            else:
                scores.append(25)
        except Exception as e:
            print(f"[Acoustic energy error] {e}")
            scores.append(25)
        # ---- 3. Spectral entropy (voicing quality) ----
        try:
            S = librosa.stft(audio_float)
            magnitude = np.abs(S)
            power = magnitude ** 2
            
            # Entropy across frequency bins (normalized)
            power_norm = power / (np.sum(power, axis=0, keepdims=True) + 1e-10)
            entropy_frames = -np.sum(power_norm * np.log(power_norm + 1e-10), axis=0)
            
            entropy_mean = np.mean(entropy_frames)
            # Low entropy (concentrated energy) = clearer voice = less stressed
            # High entropy (spread energy) = unclear/breathy = more stressed
            # Typical range: 2-6. Map to 0-100
            spectral_stress = min(100, max(0, np.clip((entropy_mean - 1.5) * 20, 0, 100)))
            scores.append(spectral_stress)
            print(f"[Acoustic] Spectral entropy: {entropy_mean:.2f} → stress={spectral_stress:.0f}")
        except Exception as e:
            print(f"[Acoustic spectral error] {e}")
            scores.append(25)
        # ---- 4. Zero crossing rate (voicing strength) ----
        try:
            zcr = librosa.feature.zero_crossing_rate(audio_float)[0]
            zcr_mean = np.mean(zcr)
            # Voiced speech: ZCR 0.05-0.2, Unvoiced/breathy: 0.2-0.5
            # High ZCR (noisy/breathy) = stressed
            voicing_stress = min(100, max(0, np.clip(zcr_mean * 300, 0, 100)))
            scores.append(voicing_stress)
            print(f"[Acoustic] ZCR: {zcr_mean:.4f} → stress={voicing_stress:.0f}")
        except Exception as e:
            print(f"[Acoustic ZCR error] {e}")
            scores.append(25)
        # ---- Average all acoustic stress indicators ----
        if scores:
            acoustic_stress = int(np.mean(scores))
        else:
            acoustic_stress = 25
        
        # Clip to valid range
        acoustic_stress = max(5, min(95, acoustic_stress))
        print(f"[Acoustic FINAL] Components={scores} → averaged={acoustic_stress}")
        return acoustic_stress
    except Exception as e:
        print(f"[Acoustic calculation failed] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 25  # Conservative default


def apply_negation_handling(text):
    """Apply negation handling for improved sentiment analysis"""
    import re
    negation_words = {"not", "no", "never", "neither", "nobody", "nothing", "nowhere", "dont",
                      "doesn't", "didn't", "won't", "can't", "couldn't", "shouldn't", "wouldn't"}
    words = text.lower().split()
    processed = []
    for i, word in enumerate(words):
        clean_word = re.sub(r'[^a-z0-9\s]', '', word)
        if i > 0:
            prev_clean = re.sub(r'[^a-z0-9\s]', '', words[i-1])
            if prev_clean in negation_words:
                processed.append(f"NEG_{word}")
            else:
                processed.append(word)
        else:
            processed.append(word)
    return " ".join(processed)

# ============================================================
# =============== CONTEXT PROCESSORS ======================
# ============================================================
@app.context_processor
def inject_gravatar_url():
    """Provide gravatar_url to all templates based on session email"""
    email = session.get('email', '')
    if email:
        gravatar_hash = hashlib.md5(email.strip().lower().encode('utf-8')).hexdigest()
        return {'gravatar_url': f"https://www.gravatar.com/avatar/{gravatar_hash}?s=140&d=identicon"}
    return {'gravatar_url': url_for('static', filename='images/symptom.png')}

# ============================================================
# =============== HELPER FUNCTIONS =======================
# ============================================================
def login_required():
    """Check if user is logged in"""
    return "user_id" in session

def parse_iso_datetime(iso_str):
    """Parse ISO format datetime string"""
    iso_str = iso_str.replace("Z", "")
    if "." in iso_str:
        iso_str = iso_str.split(".")[0]
    return datetime.fromisoformat(iso_str)

def send_email_notification(to_email, title, doctor_name, appointment_date, duration, location, notes, reminder=False):
    """Send appointment notification email"""
    with app.app_context():
        dt_obj = parse_iso_datetime(appointment_date)
        subject = f"{'Reminder: ' if reminder else ''}Appointment Scheduled: {title}"
        msg = Message(subject=subject, recipients=[to_email])
        msg.body = f"""
{'Reminder: Your appointment is in 15 minutes.' if reminder else 'Your appointment has been scheduled.'}

Title: {title}
Doctor: {doctor_name or 'N/A'}
Date & Time: {dt_obj.strftime('%d %b %Y, %I:%M %p')}
Duration: {duration or 30} minutes
Location: {location or 'N/A'}

Notes:
{notes or 'N/A'}

AI Health Care Assistant
"""
        mail.send(msg)

def schedule_reminder(appointment_id, to_email, title, doctor_name, appointment_date, duration, location, notes):
    """Schedule appointment reminder email 15 minutes before"""
    appointment_dt = parse_iso_datetime(appointment_date)
    reminder_dt = appointment_dt - timedelta(minutes=15)
    if reminder_dt <= datetime.now():
        return
    scheduler.add_job(id=f"appointment_{appointment_id}", func=send_email_notification, trigger='date', run_date=reminder_dt,
                      args=[to_email, title, doctor_name, appointment_date, duration, location, notes, True], replace_existing=True)

# ============================================================
# =============== APPOINTMENT ROUTES ======================
# ============================================================
@app.route("/appointments")
def appointments():
    """Render appointments page"""
    if not login_required():
        return redirect("/login")
    return render_template("appointments.html", email=session.get("email"))

@app.route("/api/appointments")
def get_appointments():
    """Get all appointments for logged-in user"""
    if not login_required():
        return jsonify([])
    cur = mysql.connection.cursor()
    cur.execute("SELECT * FROM appointments WHERE user_id=%s ORDER BY appointment_date", (session["user_id"],))
    appointments = cur.fetchall()
    cur.close()
    # Format datetime for JSON
    for apt in appointments:
        apt["appointment_date"] = apt["appointment_date"].strftime("%Y-%m-%dT%H:%M")
    return jsonify(appointments)

@app.route("/api/appointments", methods=["POST"])
def create_appointment():
    """Create new appointment"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    try:
        data = request.json
        if not data.get("title") or not data.get("appointment_date"):
            return jsonify({"error": "Missing title or appointment_date"}), 400
        appointment_dt = parse_iso_datetime(data["appointment_date"])
        mysql_dt = appointment_dt.strftime("%Y-%m-%d %H:%M:%S")
        cur = mysql.connection.cursor()
        cur.execute("INSERT INTO appointments (user_id, title, doctor_name, appointment_date, duration_minutes, location, notes, status) VALUES (%s,%s,%s,%s,%s,%s,%s,'scheduled')",
                    (session["user_id"], data["title"], data.get("doctor_name"), mysql_dt, data.get("duration_minutes", 30), data.get("location"), data.get("notes")))
        mysql.connection.commit()
        appointment_id = cur.lastrowid
        cur.close()
        # Send immediate confirmation email
        send_email_notification(session["email"], data["title"], data.get("doctor_name"), appointment_dt.isoformat(), data.get("duration_minutes", 30), data.get("location"), data.get("notes"), reminder=False)
        # Schedule 15-minute reminder
        schedule_reminder(appointment_id, session["email"], data["title"], data.get("doctor_name"), appointment_dt.isoformat(), data.get("duration_minutes", 30), data.get("location"), data.get("notes"))
        # Optionally notify emergency contact by email
        emergency_sent = False
        if data.get('notify_emergency'):
            try:
                cur = mysql.connection.cursor()
                cur.execute("SELECT emergency_email FROM user_profiles WHERE user_id=%s AND emergency_email IS NOT NULL", (session["user_id"],))
                profile = cur.fetchone()
                cur.close()
                if profile and profile.get('emergency_email'):
                    msg = Message(subject=f"Emergency Alert: {data['title']}", recipients=[profile['emergency_email']])
                    msg.body = f"""
EMERGENCY CONTACT ALERT

User: {session['email']}

Appointment Scheduled:
Title: {data['title']}
Doctor: {data.get('doctor_name', 'N/A')}
Date & Time: {appointment_dt.strftime('%d %b %Y, %I:%M %p')}
Location: {data.get('location', 'N/A')}

Notes:
{data.get('notes', 'N/A')}

---
This is an automated alert from AI Health Care Assistant
"""
                    mail.send(msg)
                    emergency_sent = True
            except Exception as e:
                print(f"Error sending emergency notification: {e}")
        return jsonify({"success": True, "emergency_sent": emergency_sent})
    except Exception as e:
        print("Create appointment failed:", e)
        return jsonify({"error": "Internal server error"}), 500

@app.route("/api/appointments/<int:id>/status", methods=["PUT"])
def update_appointment_status(id):
    """Update appointment status (scheduled/completed)"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    data = request.json
    status = data.get("status")
    if status not in ("scheduled", "completed"):
        return jsonify({"error": "Invalid status"}), 400
    cur = mysql.connection.cursor()
    cur.execute("UPDATE appointments SET status=%s WHERE id=%s AND user_id=%s", (status, id, session["user_id"]))
    mysql.connection.commit()
    cur.close()
    return jsonify({"success": True, "status": status})

@app.route("/api/appointments/<int:id>", methods=["DELETE"])
def delete_appointment(id):
    """Delete appointment and remove scheduled reminder"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    cur = mysql.connection.cursor()
    cur.execute("DELETE FROM appointments WHERE id=%s AND user_id=%s", (id, session["user_id"]))
    mysql.connection.commit()
    cur.close()
    # Remove scheduled reminder if it exists
    try:
        scheduler.remove_job(f"appointment_{id}")
    except:
        pass
    return jsonify({"success": True})

# ============================================================
# =============== BLOOD PRESSURE ROUTES ====================
# ============================================================
@app.route("/bloodpressure")
def bloodpressure():
    """Render blood pressure page"""
    if not login_required():
        return redirect("/login")
    return render_template("bloodpressure.html")

@app.route("/api/bp")
def get_bp():
    """Get all BP readings for logged-in user"""
    if not login_required():
        return jsonify([])
    cur = mysql.connection.cursor()
    cur.execute("SELECT * FROM blood_pressure_logs WHERE user_id=%s ORDER BY measured_at DESC LIMIT 100", (session["user_id"],))
    logs = cur.fetchall()
    cur.close()
    # Format datetime for JSON
    for log in logs:
        log["measured_at"] = log["measured_at"].strftime("%Y-%m-%d %H:%M:%S")
    return jsonify(logs)

@app.route("/api/bp", methods=["POST"])
def add_bp():
    """Add new blood pressure reading"""
    if not login_required():
        return jsonify({"error": "Unauthorized - please login first"}), 401
    try:
        data = request.json
        if not data or "systolic" not in data or "diastolic" not in data:
            return jsonify({"error": "Missing systolic or diastolic"}), 400
        systolic = int(data.get("systolic"))
        diastolic = int(data.get("diastolic"))
        # Validate ranges
        if not (70 <= systolic <= 250):
            return jsonify({"error": "Systolic must be between 70-250 mmHg"}), 400
        if not (40 <= diastolic <= 150):
            return jsonify({"error": "Diastolic must be between 40-150 mmHg"}), 400
        cur = mysql.connection.cursor()
        cur.execute("INSERT INTO blood_pressure_logs (user_id, systolic, diastolic, pulse, notes, measured_at) VALUES (%s, %s, %s, %s, %s, NOW())",
                    (session["user_id"], systolic, diastolic, data.get("pulse"), data.get("notes")))
        mysql.connection.commit()
        cur.close()
        return jsonify({"success": True, "message": "BP reading saved successfully"})
    except ValueError as e:
        return jsonify({"error": f"Invalid data format: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Database error: {str(e)}"}), 500

@app.route("/api/bp/<int:bp_id>", methods=["DELETE"])
def delete_bp(bp_id):
    """Delete blood pressure reading"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    try:
        cur = mysql.connection.cursor()
        # Ensure user can delete only their own BP record
        cur.execute("DELETE FROM blood_pressure_logs WHERE id=%s AND user_id=%s", (bp_id, session["user_id"]))
        mysql.connection.commit()
        cur.close()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": f"Failed to delete: {str(e)}"}), 500# ============================================================
# =============== AUTH ROUTES ============================
# ============================================================

@app.route("/")
def index():
    """Redirect to login page"""
    return redirect("/login")

@app.route("/login", methods=["GET", "POST"])
def login():
    """Handle user login"""
    error = None
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]
        cur = mysql.connection.cursor()
        cur.execute("SELECT * FROM users WHERE email=%s", (email,))
        user = cur.fetchone()
        cur.close()
        if not user:
            error = "Invalid email or password"
        elif not user["is_verified"]:
            error = "Please verify your email before logging in."
        elif not check_password_hash(user["password"], password):
            error = "Invalid email or password"
        else:
            session["user_id"] = user["id"]
            session["email"] = user["email"]
            return redirect("/dashboard")
    return render_template("login.html", error=error)

@app.route("/signup", methods=["GET", "POST"])
def signup():
    """Handle user registration with email verification"""
    error = None
    success = False
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]
        confirm = request.form["confirm_password"]
        if password != confirm:
            error = "Passwords do not match"
        elif len(password) < 6:
            error = "Password must be at least 6 characters"
        else:
            hashed = generate_password_hash(password)
            code = str(random.randint(100000, 999999))
            expiry = datetime.now() + timedelta(minutes=10)
            try:
                cur = mysql.connection.cursor()
                cur.execute("INSERT INTO users (email, password, is_verified, verification_code, verification_expiry) VALUES (%s,%s,%s,%s,%s)",
                            (email, hashed, False, code, expiry))
                mysql.connection.commit()
                cur.close()
                # Send verification code
                msg = Message("AI Health Verification Code", recipients=[email])
                msg.body = f"Your verification code is:\n\n{code}\n\nThis code expires in 10 minutes."
                mail.send(msg)
                session["verify_email"] = email
                return redirect(url_for("verify_code"))
            except Exception as e:
                print(e)
                error = "Email already exists."
    return render_template("signup.html", error=error, success=success)

@app.route("/verify-code", methods=["GET", "POST"])
def verify_code():
    """Verify email with OTP code"""
    email = session.get("verify_email")
    if not email:
        return redirect(url_for("signup"))
    error = None
    if request.method == "POST":
        code = request.form["code"].strip()
        cur = mysql.connection.cursor()
        cur.execute("SELECT verification_code, verification_expiry FROM users WHERE email=%s", (email,))
        user = cur.fetchone()
        if not user:
            error = "Invalid session."
        else:
            db_code = user["verification_code"]
            expiry = user["verification_expiry"]
            if expiry is None:
                error = "Verification expired."
            elif datetime.now() > expiry:
                error = "Verification code expired."
            elif code != db_code:
                error = "Invalid verification code."
            else:
                cur.execute("UPDATE users SET is_verified=1, verification_code=NULL, verification_expiry=NULL WHERE email=%s", (email,))
                mysql.connection.commit()
                session.pop("verify_email", None)
                flash("Email verified successfully. Please log in.", "success")
                cur.close()
                return redirect(url_for("login"))
        cur.close()
    return render_template("verify_code.html", error=error)

def _ensure_reset_columns():
    """Ensure reset_code and reset_expiry columns exist in users table"""
    try:
        cur = mysql.connection.cursor()
        try:
            cur.execute("ALTER TABLE users ADD COLUMN reset_code VARCHAR(255) DEFAULT NULL")
            cur.execute("ALTER TABLE users ADD COLUMN reset_expiry DATETIME DEFAULT NULL")
            mysql.connection.commit()
        except Exception:
            pass
        cur.close()
    except Exception:
        pass

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    """Handle password reset request"""
    error = None
    success = None
    if request.method == 'POST':
        email = request.form.get('email')
        if not email:
            error = 'Please provide your email.'
            return render_template('forgot_password.html', error=error)
        cur = mysql.connection.cursor()
        cur.execute('SELECT id FROM users WHERE email=%s', (email,))
        user = cur.fetchone()
        if not user:
            cur.close()
            success = 'If the email exists, a reset code was sent.'
            return render_template('forgot_password.html', success=success)
        user_id = user['id']
        code = str(secrets.randbelow(900000) + 100000)
        expiry = datetime.now() + timedelta(minutes=30)
        _ensure_reset_columns()
        try:
            cur.execute('UPDATE users SET reset_code=%s, reset_expiry=%s WHERE id=%s', (code, expiry, user_id))
            mysql.connection.commit()
        except Exception as e:
            print('Failed to save reset code:', e)
        cur.close()
        try:
            msg = Message('AI Health password reset code', recipients=[email])
            msg.body = f"Your password reset code is: {code}\n\nThis code expires in 30 minutes."
            mail.send(msg)
        except Exception as e:
            print('Failed to send reset email:', e)
        return redirect(url_for('reset_password', email=email, code=code))
    return render_template('forgot_password.html', error=error, success=success)

@app.route('/reset-password', methods=['GET', 'POST'])
def reset_password():
    """Reset password with verification code"""
    error = None
    success = None
    email = request.args.get('email') or request.form.get('email') or ''
    code = request.args.get('code') or request.form.get('code') or ''
    if request.method == 'POST':
        email = request.form.get('email')
        code = request.form.get('code')
        new = request.form.get('new_password')
        confirm = request.form.get('confirm_password')
        if not email or not code or not new or not confirm:
            error = 'Please fill all fields.'
            return render_template('reset_password.html', error=error, email=email, code=code)
        if new != confirm:
            error = 'Passwords do not match.'
            return render_template('reset_password.html', error=error, email=email, code=code)
        cur = mysql.connection.cursor()
        cur.execute('SELECT id, reset_code, reset_expiry FROM users WHERE email=%s', (email,))
        user = cur.fetchone()
        if not user:
            cur.close()
            error = 'Invalid email or code.'
            return render_template('reset_password.html', error=error, email=email, code=code)
        db_code = user.get('reset_code')
        expiry = user.get('reset_expiry')
        if not db_code or str(db_code).strip() != str(code).strip():
            error = 'Invalid reset code.'
            cur.close()
            return render_template('reset_password.html', error=error, email=email, code=code)
        if expiry is None or datetime.now() > expiry:
            error = 'Reset code expired.'
            cur.close()
            return render_template('reset_password.html', error=error, email=email, code=code)
        hashed = generate_password_hash(new)
        try:
            cur.execute('UPDATE users SET password=%s, reset_code=NULL, reset_expiry=NULL WHERE id=%s', (hashed, user['id']))
            mysql.connection.commit()
            success = 'Password reset successful. Please log in.'
        except Exception as e:
            print('Failed to reset password:', e)
            error = 'Failed to reset password.'
        cur.close()
    return render_template('reset_password.html', error=error, success=success, email=email, code=code)

@app.route("/logout")
def logout():
    """Logout user and clear session"""
    session.clear()
    return redirect("/login")

@app.route("/dashboard")
def dashboard():
    """Render dashboard with user-specific stats and recent BP chart data"""
    if not login_required():
        return redirect("/login")
    user_id = session.get("user_id")
    cur = mysql.connection.cursor()
    # Counts
    cur.execute("SELECT COUNT(*) AS c FROM blood_pressure_logs WHERE user_id=%s", (user_id,))
    bp_result = cur.fetchone()
    bp_count = bp_result.get("c", 0) if bp_result else 0
    cur.execute("SELECT COUNT(*) AS c FROM appointments WHERE user_id=%s", (user_id,))
    ap_result = cur.fetchone()
    ap_count = ap_result.get("c", 0) if ap_result else 0
    cur.execute("SELECT COUNT(*) AS c FROM symptom_reports WHERE user_id=%s", (user_id,))
    sr_result = cur.fetchone()
    sr_count = sr_result.get("c", 0) if sr_result else 0
    # Latest BP reading
    cur.execute("SELECT systolic, diastolic, measured_at FROM blood_pressure_logs WHERE user_id=%s ORDER BY measured_at DESC LIMIT 1", (user_id,))
    recent_bp = cur.fetchone()
    # BP chart data (last 30 readings)
    cur.execute("SELECT DATE(measured_at) AS d, systolic, diastolic FROM blood_pressure_logs WHERE user_id=%s ORDER BY measured_at DESC LIMIT 30", (user_id,))
    rows = cur.fetchall() or []
    cur.close()
    # Prepare chart arrays (oldest first)
    rows = list(reversed(rows))
    bp_labels = [r['d'].strftime('%Y-%m-%d') if hasattr(r['d'], 'strftime') else str(r['d']) for r in rows]
    bp_sys = [r['systolic'] for r in rows]
    bp_dia = [r['diastolic'] for r in rows]
    return render_template("dashboard.html",
                          bp_count=bp_count, ap_count=ap_count, sr_count=sr_count, recent_bp=recent_bp,
                          bp_chart={"labels": bp_labels, "systolic": bp_sys, "diastolic": bp_dia})

# ============================================================
# =============== BMI ROUTES ================================
# ============================================================
@app.route("/bmi")
def bmi():
    if not login_required():
        return redirect("/login")
    return render_template("bmi.html")

@app.route("/api/bmi")
def get_bmi():
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    cur = mysql.connection.cursor()
    cur.execute("SELECT height_cm, weight_kg FROM health_profiles WHERE user_id=%s", (session["user_id"],))
    profile = cur.fetchone()
    cur.close()
    return jsonify(profile if profile else {})

@app.route("/api/bmi", methods=["POST"])
def save_bmi():
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    data = request.json
    user_id = session["user_id"]
    cur = mysql.connection.cursor()
    cur.execute("SELECT id FROM health_profiles WHERE user_id=%s", (user_id,))
    exists = cur.fetchone()
    try:
        if exists:
            cur.execute("UPDATE health_profiles SET height_cm=%s, weight_kg=%s WHERE user_id=%s",
                        (data.get("height"), data.get("weight"), user_id))
        else:
            cur.execute("INSERT INTO health_profiles (user_id, height_cm, weight_kg) VALUES (%s,%s,%s)",
                        (user_id, data.get("height"), data.get("weight")))
        mysql.connection.commit()
        cur.close()
        return jsonify({"success": True})
    except Exception as e:
        cur.close()
        return jsonify({"success": False, "error": str(e)}), 400

# ============================================================
# =============== USER PROFILE ROUTES =======================
# ============================================================

def _ensure_profiles_table():
    cur = mysql.connection.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS user_profiles (user_id INT PRIMARY KEY, name VARCHAR(255), age INT, gender CHAR(1), address TEXT, blood_type VARCHAR(3), emergency_contact VARCHAR(255), emergency_email VARCHAR(255), avatar_url VARCHAR(512), updated_at DATETIME)")
    mysql.connection.commit()
    cur.close()

@app.route("/profile", methods=["GET", "POST"])
def profile():
    if not login_required():
        return redirect('/login')

    user_id = session.get('user_id')
    email = session.get('email')
    error = None
    success = False

    _ensure_profiles_table()

    cur = mysql.connection.cursor()
    cur.execute("SELECT * FROM user_profiles WHERE user_id=%s", (user_id,))
    user_profile = cur.fetchone()
    if request.method == 'POST' and request.form.get('action') == 'save_profile':
        name = request.form.get('name')
        age = request.form.get('age') or None
        gender = request.form.get('gender') or None
        address = request.form.get('address')
        blood_type = request.form.get('blood_type') or None
        emergency_contact = request.form.get('emergency_contact')
        emergency_email = request.form.get('emergency_email')
        try:
            if user_profile:
                cur.execute("UPDATE user_profiles SET name=%s, age=%s, gender=%s, address=%s, blood_type=%s, emergency_contact=%s, emergency_email=%s, updated_at=NOW() WHERE user_id=%s",
                            (name, age, gender, address, blood_type, emergency_contact, emergency_email, user_id))
            else:
                cur.execute("INSERT INTO user_profiles (user_id, name, age, gender, address, blood_type, emergency_contact, emergency_email, updated_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,NOW())",
                            (user_id, name, age, gender, address, blood_type, emergency_contact, emergency_email))
            mysql.connection.commit()
            success = True
            cur.execute("SELECT * FROM user_profiles WHERE user_id=%s", (user_id,))
            user_profile = cur.fetchone()
        except Exception as e:
            print('Profile save failed:', e)
            error = 'Failed to save profile. Please try again.'
        # Build gravatar URL for avatar display
    email_norm = (email or '').strip().lower().encode('utf-8')
    gravatar_hash = hashlib.md5(email_norm).hexdigest() if email_norm else ''
    gravatar_url = f"https://www.gravatar.com/avatar/{gravatar_hash}?s=140&d=identicon"
    cur.close()
    return render_template('profile.html', email=email, user_profile=user_profile or {}, success=success, error=error, gravatar_url=gravatar_url)

@app.route('/profile/change-password', methods=['POST'])
def profile_change_password():
    if not login_required():
        return redirect('/login')
    current = request.form.get('current_password', '')
    new = request.form.get('new_password', '')
    confirm = request.form.get('confirm_password', '')
    if not current or not new or not confirm:
        flash('Please fill all password fields.', 'error')
        return redirect('/profile')
    if new != confirm:
        flash('New passwords do not match.', 'error')
        return redirect('/profile')
    cur = mysql.connection.cursor()
    cur.execute('SELECT password FROM users WHERE id=%s', (session['user_id'],))
    user = cur.fetchone()
    if not user or not check_password_hash(user['password'], current):
        cur.close()
        flash('Current password is incorrect.', 'error')
        return redirect('/profile')
    hashed = generate_password_hash(new)
    cur.execute('UPDATE users SET password=%s WHERE id=%s', (hashed, session['user_id']))
    mysql.connection.commit()
    cur.close()
    flash('Password changed successfully.', 'success')
    return redirect('/profile')

# ============================================================
# =============== SYMPTOM CHECKER =========================
# ============================================================

@app.route("/symptom-checker", methods=['GET', 'POST'])
def symptom_checker():
    if not login_required():
        return redirect("/login")
    result = None
    cols = []
    if request.method == "POST":
        try:
            symptoms = request.form.getlist("symptoms[]")
            days = int(request.form.get("days", 1))
            import pickle, pandas as pd, numpy as np, csv, json
            # Load model
            with open('model/model.pkl', 'rb') as f:
                model = pickle.load(f)
            with open('model/cols.json', 'r') as f:
                cols = json.load(f)
            # Load metadata
            description_dict = {}
            precaution_dict = {}
            with open('MasterData/symptom_Description.csv') as f:
                for row in csv.reader(f):
                    if len(row) >= 2:
                        description_dict[row[0].lower().replace(' ', '_')] = row[1]
            with open('MasterData/symptom_precaution.csv') as f:
                for row in csv.reader(f):
                    if len(row) >= 5:
                        precaution_dict[row[0].lower().replace(' ', '_')] = [row[1], row[2], row[3], row[4]]
            # Predict disease
            input_vector = pd.DataFrame([[1 if c in symptoms else 0 for c in cols]], columns=cols)
            probs = model.predict_proba(input_vector)[0]
            diseases = model.classes_
            ranked = sorted(zip(diseases, probs), key=lambda x: x[1], reverse=True)
            primary_disease = ranked[0][0]
            confidence = round(ranked[0][1] * 100, 2)
            disease_key = primary_disease.lower().replace(' ', '_')
            description = description_dict.get(disease_key, "No description available.")
            precautions = precaution_dict.get(disease_key, ["Consult a doctor"] * 4)
            result = {"disease": primary_disease.replace('_', ' '), "confidence": confidence, "description": description,
                      "precautions": precautions, "condition_msg": "Please consult with a healthcare professional for accurate diagnosis.",
                      "top_predictions": [{"disease": d.replace('_', ' '), "confidence": round(p * 100, 2)} for d, p in ranked[:5]]}
        except Exception as e:
            result = {"error": f"Prediction error: {str(e)}"}
    # Load cols for autocomplete
    try:
        import json
        with open('model/cols.json', 'r') as f:
            cols = json.load(f)
    except:
        cols = []
    return render_template("symptom_checker.html", result=result, cols=cols)

# ============================================================
# =============== STRESS CALCULATION UTILITIES ==============
# ============================================================

def predict_emotion_from_image(image_data):
    """Predict emotion from image using ResNet18 with balanced temperature scaling"""
    if facial_model is None:
        return {"emotion": "Unknown", "confidence": 0, "face_detected": False, "error": "Model not loaded"}
    try:
        face_detected = detect_face_in_image(image_data)
        if not face_detected:
            return {"emotion": "No Face", "confidence": 0, "face_detected": False, "error": "No face detected"}
        tensor = preprocess_image(image_data)
        if tensor is None:
            return {"emotion": "Unknown", "confidence": 0, "face_detected": False, "error": "Invalid image"}
        with torch.no_grad():
            outputs = facial_model(tensor)
            
            # Temperature scaling to flatten probabilities and show all emotions more fairly
            # Higher temperature = more balanced distribution across all emotions
            temperature = 2.0  # Increase this value (1.5-3.0) for more balanced predictions
            scaled_outputs = outputs / temperature
            probs = torch.softmax(scaled_outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)
            
        emotion = EMOTION_LABELS[predicted.item()]
        confidence_pct = confidence.item() * 100
        return {"emotion": emotion, "confidence": round(confidence_pct, 2), "stress_weight": EMOTION_STRESS_WEIGHT.get(emotion, 0.5), "face_detected": True}
    except Exception as e:
        print(f"[Emotion prediction error] {e}")
        return {"emotion": "Unknown", "confidence": 0, "face_detected": False, "error": str(e)}

def predict_voice_stress(audio_int16, sample_rate):
    """
    FINAL VOICE STRESS (0–100 realistic)
    Combines:
    - acoustic stress
    - SVM stress probability
    - smoothing
    """

    BASELINE = 5
    audio_float = audio_int16.astype(np.float32) / 32768.0
    audio_float = np.clip(audio_float, -1, 1)

    if sample_rate != 16000:
        audio_float = librosa.resample(audio_float, orig_sr=sample_rate, target_sr=16000)
        sample_rate = 16000
    # ------------------ SILENCE / NOISE GATE ------------------
    rms = np.mean(np.abs(audio_float))

# ignore very small sound / background noise
    if rms < 0.01:
       return {
        "emotion": "silent",
        "confidence": 100,
        "stress_score": 5,
        "stress_level": "Calm",
        "acoustic_component": 5,
        "svm_component": 5
    }

    # ------------------ acoustic ------------------
    if len(audio_float) > sample_rate * 0.4:
        acoustic = calculate_acoustic_stress(audio_float, sample_rate)
    else:
        acoustic = BASELINE
    # ------------------ SVM ------------------
    feats = extract_voice_features(audio_int16, sample_rate)

    if feats is not None and voice_model:
        feats_scaled = voice_scaler.transform(feats.reshape(1, -1))
        probs = voice_model.predict_proba(feats_scaled)[0]

        class_map = dict(zip(voice_model.classes_, probs))
        stress_prob = class_map.get("stress", 0.5)

        # 🔴 FIX: full dynamic mapping
       # compress mid-range predictions
        svm_score = int((stress_prob ** 2) * 100)


        confidence = int(max(probs) * 100)
        emotion = "stress" if stress_prob > 0.5 else "calm"

    else:
        svm_score = BASELINE
        confidence = 50
        emotion = "neutral"
    # ------------------ combine ------------------
    combined = int(0.85 * svm_score + 0.15 * acoustic)
    combined = max(5, combined - 10)
    VOICE_STRESS_HISTORY.append(combined)

    # 🔴 FIX: softer smoothing
    if len(VOICE_STRESS_HISTORY) > 3:
        smooth = int(
            0.6 * combined +
            0.4 * np.mean(list(VOICE_STRESS_HISTORY)[-5:])
        )
    else:
        smooth = combined
    smooth = max(5, min(95, smooth))
    # ------------------ level ------------------
    if smooth < 25:
        level = "Calm"
    elif smooth < 45:
        level = "Mild"
    elif smooth < 65:
        level = "Moderate"
    elif smooth < 80:
        level = "High"
    else:
        level = "Extreme"

    print(f"[VOICE] svm={svm_score} acoustic={acoustic} final={smooth}")

    return {
        "emotion": emotion,
        "confidence": confidence,
        "stress_score": smooth,
        "stress_level": level,
        "acoustic_component": acoustic,
        "svm_component": svm_score
    }

def analyze_text_sentiment(text):
    """Analyze text sentiment using Logistic Regression model"""
    if text_model is None or text_vectorizer is None:
        return {"probabilities": {"normal": 0.33, "anxiety": 0.33, "depression": 0.34},
                "reply": "Thank you for sharing.", "dominant": "normal"}
    try:
        processed_text = apply_negation_handling(text)
        text_vec = text_vectorizer.transform([processed_text])
        probs = text_model.predict_proba(text_vec)[0]
        classes = text_model.classes_
        prob_dict = {classes[i]: round(float(probs[i]), 3) for i in range(len(classes))}
        dominant = max(prob_dict.items(), key=lambda x: x[1])[0]
        responses = {"depression": "I hear you. It sounds like you're going through something difficult.", "anxiety": "That sounds stressful. Deep breathing can help.", "normal": "Thank you for sharing."}
        reply = responses.get(dominant, "Thank you for sharing.")
        print(f"[SENTIMENT] Text='{text[:30]}...' | Probs={prob_dict} | Dominant={dominant}")
        return {"probabilities": prob_dict, "reply": reply, "dominant": dominant}
    except Exception as e:
        print(f"[Text sentiment error] {e}")
        return {"probabilities": {"normal": 0.5, "anxiety": 0.25, "depression": 0.25}, "reply": "Thank you for sharing.", "dominant": "normal"}

def calculate_facial_stress(emotion_history):
    """
    Correct facial stress.
    Neutral/Happy → low
    Angry/Fear/Sad → high
    """
    if not emotion_history:
        return 20
    weights = {
        "Happy": 5,
        "Neutral": 15,
        "Surprise": 20,
        "Sad": 60,
        "Fear": 75,
        "Angry": 85,
        "Disgust": 70
    }
    vals = [weights.get(e, 30) for e in emotion_history]
    avg = np.mean(vals)
    # smoothing curve
    avg = (avg * 0.85) + 5

    return int(max(5, min(95, avg)))

def calculate_audio_stress_from_scores(audio_scores):
    if not audio_scores:
        return 25
    avg = np.mean(audio_scores)
    # variance boost → more realistic
    if len(audio_scores) > 5:
        variance = np.std(audio_scores)
        avg += variance * 0.5
    # curve smoothing
    avg = (avg * 0.9) + 3

    return int(max(5, min(95, avg)))


def calculate_text_stress(text_sentiments):
    if not text_sentiments:
        return 25
    scores = []
    for sent in text_sentiments:
        anxiety = float(sent.get("Anxiety", 0))
        depression = float(sent.get("Depression", 0))
        normal = float(sent.get("Normal", 0))
        stress_prob = float(sent.get("Stress", 0))
        bipolar = float(sent.get("Bipolar", 0))
        personality = float(sent.get("Personality disorder", 0))
        suicidal = float(sent.get("Suicidal", 0))

        distress = (
            anxiety * 80 +
            depression * 90 +
            stress_prob * 85 +
            suicidal * 100 +
            bipolar * 60 +
            personality * 50
        )

        calm = normal * 70

        score = distress - calm
        score = max(5, min(95, score))
        scores.append(score)
    avg = np.mean(scores)
    # smooth curve
    avg = (avg * 0.9) + 5
    final_score = int(max(5, min(95, avg)))
    first = text_sentiments[0]
    dominant = max(first.items(), key=lambda x: x[1])[0]
    print(
        f"[TEXT DEBUG] "
        f"A={first.get('Anxiety',0):.2f} "
        f"D={first.get('Depression',0):.2f} "
        f"N={first.get('Normal',0):.2f} "
        f"S={first.get('Stress',0):.2f} | "
        f"Final={final_score}% | Dominant={dominant}"
    )
    return final_score

def calculate_bp_stress(bp_readings):
    if not bp_readings:
        return 35
    sys_vals = [bp['systolic'] for bp in bp_readings]
    dia_vals = [bp['diastolic'] for bp in bp_readings]
    avg_sys = np.mean(sys_vals)
    avg_dia = np.mean(dia_vals)
    # base stress from level
    if avg_sys < 120 and avg_dia < 80:
        stress = 25
    elif avg_sys < 130:
        stress = 40
    elif avg_sys < 140:
        stress = 60
    else:
        stress = 80
    # variation boost
    if len(sys_vals) > 2:
        stress += np.std(sys_vals) * 0.3

    return int(max(30, min(100, stress)))

def calculate_combined_stress(session_data):
    facial = calculate_facial_stress(session_data.get('emotion_history', []))
    audio  = calculate_audio_stress_from_scores(session_data.get('audio_stress_scores', []))
    text   = calculate_text_stress(session_data.get('text_sentiment', []))
    bp     = calculate_bp_stress(session_data.get('bp_readings', []))
    values = {
        "facial": facial,
        "audio": audio,
        "text": text,
        "bp": bp
    }
    # 🔴 NEW WEIGHTS (more balanced)
    weights = {
        "facial": 0.25,
        "audio": 0.25,
        "text": 0.35,
        "bp": 0.15
    }
    active = {k: v for k, v in values.items() if v is not None}
    total_weight = sum(weights[k] for k in active)
    combined = sum(active[k] * weights[k] for k in active) / total_weight
    final = int(max(5, min(95, combined)))
    breakdown = {k: int(v) for k, v in values.items()}
    print(f"[FINAL DEBUG] Combined={final} | {breakdown}")
    return final, breakdown

def get_intervention_by_stress(stress_level, language="en"):
    """Get intervention recommendations based on stress level"""
    level = "high" if stress_level >= 70 else ("moderate" if stress_level >= 40 else "low")
    intervention = INTERVENTIONS.get(level, {}).get(language, INTERVENTIONS[level].get('en', {}))
    return {"stress_level": stress_level, "level": level, **intervention}

def _ensure_facial_session_table():
    """Create facial_expression_sessions table if it doesn't exist, and ensure all columns exist"""
    try:
        cur = mysql.connection.cursor()
        cur.execute("""CREATE TABLE IF NOT EXISTS facial_expression_sessions (
            id INT AUTO_INCREMENT PRIMARY KEY, user_id INT NOT NULL,
            session_date DATETIME DEFAULT CURRENT_TIMESTAMP, duration_seconds INT,
            dominant_emotion VARCHAR(50), stress_level FLOAT, mental_status VARCHAR(255),
            stress_breakdown JSON, created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id))""")
        mysql.connection.commit()
        # Ensure stress_breakdown column exists (for existing tables)
        cur.execute("SHOW COLUMNS FROM facial_expression_sessions LIKE 'stress_breakdown'")
        if not cur.fetchone():
            cur.execute("ALTER TABLE facial_expression_sessions ADD COLUMN stress_breakdown JSON")
            mysql.connection.commit()
        cur.close()
    except Exception as e:
        print(f"[DB Table creation error] {e}")

# ============================================================
# =============== FACIAL EXPRESSION ROUTES =================
# ============================================================

@app.route("/facial-expression")
def facial_expression():
    """Render facial expression recognition page"""
    if not login_required():
        return redirect("/login")
    return render_template("facial_expression.html")

@app.route("/api/facial/session/start", methods=["POST"])
def start_facial_session():
    """Start a new facial expression session"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    try:
        data = request.json
        duration = data.get("duration", 120)
        user_id = session["user_id"]
        session_id = f"{user_id}_{int(datetime.now().timestamp())}"
        FACIAL_SESSIONS[session_id] = {
            "user_id": user_id, "start_time": datetime.now(), "duration": duration,
            "emotion_history": deque(maxlen=300), "audio_history": deque(maxlen=300),
            "audio_stress_scores": deque(maxlen=300), "text_sentiment": deque(maxlen=300),
            "bp_readings": deque(maxlen=50), "active": True
        }
        return jsonify({"success": True, "session_id": session_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/facial/predict", methods=["POST"])
def facial_predict():
    """Predict emotion from video frame"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    try:
        data = request.json
        image_data = data.get("image")
        session_id = data.get("session_id")
        if not image_data:
            return jsonify({"error": "No image provided"}), 400
        
        result = predict_emotion_from_image(image_data)
        
        # Track only if face was detected
        if result.get("face_detected") and session_id in FACIAL_SESSIONS:
            sess = FACIAL_SESSIONS[session_id]
            sess['emotion_history'].append(result.get("emotion", "Neutral"))
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/facial/audio_frame", methods=["POST"])
def facial_audio_frame():
    """Process audio frame for voice stress detection"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401

    try:
        data = request.json
        if not data:
            return jsonify({"success": False, "error": "No JSON data provided"}), 400
            
        audio_b64 = data.get("audio")
        sample_rate = data.get("sample_rate")
        session_id = data.get("session_id")

        if not audio_b64:
            return jsonify({"success": False, "error": "No audio provided"}), 400
        
        if not sample_rate:
            sample_rate = 16000
        else:
            try:
                sample_rate = int(sample_rate)
            except (ValueError, TypeError):
                sample_rate = 16000

        # Decode base64 audio
        try:
            audio_bytes = base64.b64decode(audio_b64)
        except Exception as e:
            print(f"[Audio decode error] {e}")
            return jsonify({"success": False, "error": f"Invalid base64 audio: {str(e)}"}), 400

        # Convert to numpy array
        try:
            audio_chunk = np.frombuffer(audio_bytes, dtype=np.int16)
            if len(audio_chunk) == 0:
                return jsonify({"success": False, "error": "Empty audio chunk"}), 400
        except Exception as e:
            print(f"[Audio frombuffer error] {e}")
            return jsonify({"success": False, "error": f"Invalid audio format: {str(e)}"}), 400

        # Append chunk to buffer
        AUDIO_BUFFER.append(audio_chunk)
        # Merge all buffered audio
        try:
            audio_int16 = np.concatenate(list(AUDIO_BUFFER))
        except Exception as e:
            print(f"[Audio concatenate error] {e}")
            AUDIO_BUFFER.clear()
            return jsonify({"success": False, "error": f"Audio merge failed: {str(e)}"}), 400

        # Predict only if buffer has at least 0.5 seconds of audio (faster response)
        if len(audio_int16) < int(sample_rate * 0.5):
            return jsonify({"success": True})
        try:
            result = predict_voice_stress(audio_int16, sample_rate)
        except Exception as e:
            print(f"[Voice stress prediction error] {e}")
            return jsonify({"success": False, "error": f"Prediction failed: {str(e)}"}), 500

        # Store in session - ALWAYS store, don't check session_id existence
        if session_id in FACIAL_SESSIONS:
            sess = FACIAL_SESSIONS[session_id]
            sess["audio_history"].append(result.get("emotion", "neutral"))
            sess["audio_stress_scores"].append(result.get("stress_score", 20))
            # Debug logging
            print(f"[Audio stored] Session {session_id}: stress={result.get('stress_score')}, total={len(sess['audio_stress_scores'])}")
        else:
            print(f"[Audio WARNING] Session {session_id} not found in FACIAL_SESSIONS")

        result["success"] = True
        return jsonify(result)

    except Exception as e:
        print(f"[Audio frame endpoint error] {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": f"Server error: {str(e)}"}), 500

@app.route("/api/facial/session/init", methods=["POST"])
def init_facial_session():
    """Initialize a new facial expression session at page load"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    
    try:
        user_id = session["user_id"]
        session_id = f"{user_id}_{int(datetime.now().timestamp())}"
        
        FACIAL_SESSIONS[session_id] = {
            "user_id": user_id,
            "start_time": datetime.now(),
            "duration": 120,
            "emotion_history": deque(maxlen=300),
            "audio_history": deque(maxlen=300),
            "audio_stress_scores": deque(maxlen=300),
            "text_sentiment": deque(maxlen=300),
            "bp_readings": deque(maxlen=50),
            "active": True
        }
        
        print(f"[Session Init] Created session {session_id} for user {user_id}")
        return jsonify({"success": True, "session_id": session_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/chat", methods=["POST"])
def chat_endpoint():
    """Chat endpoint for text sentiment analysis during session"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    
    try:
        data = request.json
        session_id = data.get("session_id")
        message = data.get("message", "")
        
        if not session_id:
            return jsonify({"error": "Missing session_id"}), 400
        
        if not message:
            return jsonify({"error": "Empty message"}), 400
        
        sentiment_result = analyze_text_sentiment(message)
        
        # Track sentiment in session
        if session_id and session_id in FACIAL_SESSIONS:
            sess = FACIAL_SESSIONS[session_id]
            sess['text_sentiment'].append(sentiment_result.get('probabilities', {}))
            print(f"[Text stored] Session {session_id}: sentiment={sentiment_result.get('dominant')}, total={len(sess['text_sentiment'])}")
        else:
            print(f"[Text WARNING] Session {session_id} not found")
        
        return jsonify({
            "reply": sentiment_result.get("reply"),
            "probabilities": sentiment_result.get("probabilities"),
            "dominant": sentiment_result.get("dominant"),
            "session_id": session_id
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/facial/bp_reading", methods=["POST"])
def facial_bp_reading():
    """Save BP reading during facial expression session"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    try:
        data = request.json
        systolic = data.get("systolic")
        diastolic = data.get("diastolic")
        session_id = data.get("session_id")
        user_id = session["user_id"]
        
        if not systolic or not diastolic:
            return jsonify({"error": "Missing BP values"}), 400
        
        # Track in session
        if session_id in FACIAL_SESSIONS:
            sess = FACIAL_SESSIONS[session_id]
            sess['bp_readings'].append({"systolic": int(systolic), "diastolic": int(diastolic)})
            print(f"[BP stored] Session {session_id}: {systolic}/{diastolic}, total={len(sess['bp_readings'])}")
        else:
            print(f"[BP WARNING] Session {session_id} not found for BP tracking")
        
        # Save to database
        cur = mysql.connection.cursor()
        cur.execute("INSERT INTO blood_pressure_logs (user_id, systolic, diastolic, notes, measured_at) VALUES (%s,%s,%s,%s,NOW())",
                    (user_id, int(systolic), int(diastolic), "Recorded during facial expression session"))
        mysql.connection.commit()
        cur.close()
        return jsonify({"success": True, "message": "BP reading saved"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/facial/session/stop", methods=["POST"])
def stop_facial_session():
    """Stop session and calculate final stress score with all modalities contributing"""
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    try:
        data = request.json
        session_id = data.get("session_id")
        language = data.get("language", "en")
        user_id = session["user_id"]

        _ensure_facial_session_table()

        sess = FACIAL_SESSIONS.get(session_id, {})
        if not sess:
            return jsonify({"error": "Session not found"}), 404

        # Fetch user's BP readings from database if not already in session
        if not sess.get('bp_readings') or len(sess.get('bp_readings', [])) == 0:
            try:
                cur = mysql.connection.cursor()
                cur.execute(
                    "SELECT systolic, diastolic FROM blood_pressure_logs WHERE user_id=%s ORDER BY measured_at DESC LIMIT 5",
                    (user_id,)
                )
                bp_rows = cur.fetchall()
                cur.close()
                if bp_rows:
                    for row in bp_rows:
                        sess['bp_readings'].append({
                            "systolic": row['systolic'],
                            "diastolic": row['diastolic']
                        })
                    print(f"[BP loaded] Loaded {len(bp_rows)} BP readings from database for user {user_id}")
            except Exception as e:
                print(f"[BP fetch error] {e}")

        final_stress, breakdown = calculate_combined_stress(sess)
        # Determine dominant emotion from facial history
        emotion_history = list(sess.get('emotion_history', []))
        dominant_emotion = Counter(emotion_history).most_common(1)[0][0] if emotion_history else "Neutral"
        # Mental status categorization
        if final_stress >= 70:
            mental_status = "High Stress - Seek Support"
        elif final_stress >= 40:
            mental_status = "Moderate Stress"
        else:
            mental_status = "Low Stress - Good"

        elapsed = int((datetime.now() - sess.get('start_time', datetime.now())).total_seconds())
        # Intervention suggestions based on stress level
        intervention = get_intervention_by_stress(final_stress, language)

        # Save session to database
        try:
            cur = mysql.connection.cursor()
            cur.execute("""
                INSERT INTO facial_expression_sessions 
                (user_id, duration_seconds, dominant_emotion, stress_level, mental_status, stress_breakdown) 
                VALUES (%s,%s,%s,%s,%s,%s)
            """, (
                user_id,
                elapsed,
                dominant_emotion,
                final_stress,
                mental_status,
                json.dumps(breakdown)
            ))
            mysql.connection.commit()
            cur.close()
        except Exception as e:
            print(f"[DB save error] {e}")

        # Cleanup session buffers
        AUDIO_BUFFER.clear()
        VOICE_STRESS_HISTORY.clear()
        if session_id in FACIAL_SESSIONS:
            del FACIAL_SESSIONS[session_id]

        # Return final session summary
        return jsonify({
            "success": True,
            "stress_level": final_stress,
            "mental_status": mental_status,
            "dominant_emotion": dominant_emotion,
            "duration_seconds": elapsed,
            "breakdown": breakdown,
            "intervention": intervention
        })

    except Exception as e:
        print(f"[Stop session error] {e}")
        return jsonify({"error": str(e)}), 500
    
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)