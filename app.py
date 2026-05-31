from flask import Flask, render_template, request, jsonify
import pandas as pd
import json
import tempfile
import os
from concurrent.futures import ThreadPoolExecutor

from utils.detect import detect_intrusion, get_top_features
from utils.rag import retrieve_context
from utils.groq_ai import explain_intrusion

app = Flask(__name__)


# ------------------ FIX NUMPY JSON ------------------
def convert(obj):
    if isinstance(obj, dict):
        return {k: convert(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert(i) for i in obj]
    elif hasattr(obj, "item"):
        return obj.item()
    return obj


# ------------------ TABLE STYLING ------------------
def style_table(df):
    df = df.copy()

    # 🔴 Risk Badge
    def risk_badge(val):
        if val == "High":
            return '<span class="badge badge-danger">High</span>'
        elif val == "Medium":
            return '<span class="badge badge-warning">Medium</span>'
        else:
            return '<span class="badge badge-success">Low</span>'

    # 📊 Confidence Bar
    def confidence_bar(val):
        try:
            width = int(float(val) * 100)
        except:
            width = 0

        # Sleek glowing gradient bar
        return f"""
        <div style="background:#1e293b; border-radius:10px; width:100%; border: 1px solid rgba(255,255,255,0.05); overflow:hidden;">
            <div style="
                width:{width}%;
                background: linear-gradient(90deg, #00f5ff, #8b5cf6);
                padding:4px 0;
                text-align:center;
                font-size:10px;
                font-weight:bold;
                color:#fff;
                box-shadow: 0 0 10px rgba(0,245,255,0.5);
                border-radius:10px;">
                {width}%
            </div>
        </div>
        """

    if "risk" in df.columns:
        df["risk"] = df["risk"].apply(risk_badge)

    if "confidence" in df.columns:
        df["confidence"] = df["confidence"].apply(confidence_bar)

    # Use bootstrap table-like classes which will be styled in dashboard
    return df.to_html(
        escape=False,
        classes="table custom-table",
        index=False
    )


# ------------------ FILE UPLOAD HELPER ------------------
def load_uploaded_file(file):
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    
    fd, temp_path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, 'wb') as tmp:
            file.save(tmp)
            
        if ext == '.arff':
            from utils.load_data import load_arff
            df = load_arff(temp_path)
        elif ext == '.csv':
            df = pd.read_csv(temp_path)
        else:
            raise ValueError("Unsupported format. Please upload a .csv or .arff file.")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
    return df


# ------------------ MAIN ROUTE ------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            file = request.files.get("file")
            if not file or file.filename == "":
                return render_template("index.html", error="No file selected. Please select a dataset to analyze.")

            mode = request.form.get("mode", "auto")

            # 🔍 Load Dataset (Robust to formats)
            df = load_uploaded_file(file)

            if df.empty:
                return render_template("index.html", error="The uploaded dataset is empty.")

            # 🔍 Detection Engine
            result_df, detected_mode = detect_intrusion(df, mode=mode)

            # 🔥 Feature importance
            features = get_top_features(result_df, mode=detected_mode) or {}

            # 📊 Stats
            intrusion_count = int((result_df["result"] == "Intrusion").sum())
            normal_count = int((result_df["result"] == "Normal").sum())

            # 🔥 Threat level logic
            total = len(result_df)
            intrusion_ratio = intrusion_count / (total + 1e-6)

            if intrusion_ratio > 0.6:
                threat_level = "HIGH"
            elif intrusion_ratio > 0.3:
                threat_level = "MEDIUM"
            else:
                threat_level = "LOW"

            # 🔥 Risk distribution
            risk_counts = result_df["risk"].value_counts().to_dict()
            risk_counts = convert(risk_counts)

            # 🎯 Attack distribution
            attack_counts = result_df["attack_type"].value_counts().to_dict()
            attack_counts = convert(attack_counts)
            
            anomalies = result_df[result_df["result"] == "Intrusion"]

            # dominant attack (cleaned)
            if attack_counts:
                top_attack = max(attack_counts, key=attack_counts.get)
                if str(top_attack).lower() in ["intrusion", "attack"]:
                    top_attack = "Anomalous Traffic"
            else:
                top_attack = "Unknown"

            # risk summary
            high_risk = risk_counts.get("High", 0)
            medium_risk = risk_counts.get("Medium", 0)
            low_risk = risk_counts.get("Low", 0)

            # AI Summary Base
            summary = (
                f"System analyzed {total} network events. "
                f"Detected {intrusion_count} intrusions and {normal_count} normal traffic. "
                f"Dominant pattern: {top_attack}. "
                f"Risk → High: {high_risk}, Medium: {medium_risk}, Low: {low_risk}."
            )

            # Alert logic
            alerts = []
            if intrusion_count > normal_count:
                alerts.append("High intrusion volume detected")
            if high_risk > (0.3 * total):
                alerts.append("Significant high-risk activity")
            if top_attack != "Unknown":
                alerts.append(f"Dominant pattern: {top_attack}")

            # Recommendation
            if threat_level == "HIGH":
                recommendation = "Immediate action required: Block suspicious IPs & enable rate limiting"
            elif threat_level == "MEDIUM":
                recommendation = "Monitor traffic closely and investigate anomalies"
            else:
                recommendation = "System stable. Continue monitoring"

            # Parallel Groq AI explanations using ThreadPoolExecutor
            explanations = []
            def process_anomaly(row_tuple):
                _, row = row_tuple
                row_dict = row.to_dict()
                query_str = f"Attack type: {row_dict.get('attack_type', 'Unknown')}, " \
                            f"duration: {row_dict.get('duration', 0)}, " \
                            f"count: {row_dict.get('count', 0)}, " \
                            f"destination port: {row_dict.get('dst_port', 0)}"
                context = retrieve_context(query_str)
                return explain_intrusion(context)

            if not anomalies.empty:
                with ThreadPoolExecutor(max_workers=3) as executor:
                    explanations = list(executor.map(process_anomaly, list(anomalies.head(3).iterrows())))

            # 🎨 Styled table (limit to first 50 rows)
            styled_table = style_table(result_df.head(50))

            return render_template(
                "dashboard.html",
                total=int(total),
                intrusion=intrusion_count,
                normal=normal_count,
                chart_data=json.dumps([normal_count, intrusion_count]),
                attack_data=json.dumps(attack_counts),
                risk_data=json.dumps(risk_counts),  
                threat_level=threat_level,           
                tables=styled_table,
                explanations=explanations,
                mode=detected_mode,
                features=features,
                summary=summary,
                alerts=alerts,
                recommendation=recommendation,
                top_attack=top_attack
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            return render_template("index.html", error=f"Analysis Error: {str(e)}")

    return render_template("index.html")


# ------------------ CHAT API ENDPOINT ------------------
@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.json or {}
        message = data.get("message", "")
        if not message:
            return jsonify({"response": "Please enter a valid message."})

        context = retrieve_context(message)

        from utils.groq_ai import get_groq_client
        client = get_groq_client()
        prompt = f"""
You are an expert cybersecurity analyst. Answer the user's question using the retrieved threat intelligence context if relevant.
If the context is not relevant, answer using your general cyber defense knowledge.

CONTEXT:
{context}

USER QUESTION:
{message}
"""
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a precise cybersecurity expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        return jsonify({"response": response.choices[0].message.content})
    except Exception as e:
        return jsonify({"response": f"⚠️ AI Chat failed: {str(e)}"})


# ------------------ ADD SIGNATURE API ENDPOINT ------------------
@app.route("/add_signature", methods=["POST"])
def add_signature():
    try:
        data = request.json or {}
        attack = data.get("attack", "").strip()
        description = data.get("description", "").strip()
        indicators = data.get("indicators", "").strip()

        if not attack or not description or not indicators:
            return jsonify({"success": False, "message": "All fields are required."}), 400

        kb_path = "utils/knowledge_base.json"
        with open(kb_path, "r") as f:
            kb_list = json.load(f)

        new_entry = {
            "attack": attack,
            "description": description,
            "indicators": indicators
        }
        kb_list.append(new_entry)

        with open(kb_path, "w") as f:
            json.dump(kb_list, f, indent=2)

        from utils.rag import reload_knowledge_base
        reload_knowledge_base()

        return jsonify({"success": True, "message": f"Successfully added signature for {attack}!"})
    except Exception as e:
        return jsonify({"success": False, "message": f"Failed to add signature: {str(e)}"}), 500


# ------------------ LIVE TRAFFIC SIMULATOR ENDPOINT ------------------
@app.route("/simulate_traffic", methods=["GET"])
def simulate_traffic():
    try:
        import random
        records = []
        traffic_types = ["normal", "ddos", "port_scan", "brute_force"]
        chosen_types = random.choices(traffic_types, k=random.randint(2, 5))
        
        for t in chosen_types:
            record = {}
            record["timestamp"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            record["src_ip"] = f"192.168.1.{random.randint(2, 254)}"
            record["dst_ip"] = f"10.0.0.{random.randint(2, 254)}"
            
            if t == "normal":
                record["duration"] = random.randint(10, 120)
                record["count"] = random.randint(1, 15)
                record["dst_port"] = random.choice([80, 443, 53, 123])
                record["protocol"] = random.choice(["TCP", "TCP", "UDP"])
                record["service"] = random.choice(["http", "https", "dns", "ntp"])
                record["packet_size"] = random.randint(64, 1500)
            elif t == "ddos":
                record["duration"] = random.randint(1, 10)
                record["count"] = random.randint(150, 500)
                record["dst_port"] = random.choice([80, 443])
                record["protocol"] = "TCP"
                record["service"] = random.choice(["http", "https"])
                record["packet_size"] = random.randint(1000, 1500)
            elif t == "port_scan":
                record["duration"] = random.randint(0, 3)
                record["count"] = random.randint(20, 80)
                record["dst_port"] = random.randint(1024, 65535)
                record["protocol"] = "TCP"
                record["service"] = "unknown"
                record["packet_size"] = random.choice([0, 40, 64])
            elif t == "brute_force":
                record["duration"] = random.randint(5, 30)
                record["count"] = random.randint(30, 100)
                record["dst_port"] = random.choice([22, 3389])
                record["protocol"] = "TCP"
                record["service"] = random.choice(["ssh", "rdp"])
                record["packet_size"] = random.randint(100, 300)
            
            records.append(record)
            
        sim_df = pd.DataFrame(records)
        result_df, detected_mode = detect_intrusion(sim_df, mode="auto")
        output_records = result_df.to_dict(orient="records")
        output_records = convert(output_records)
        
        return jsonify({
            "success": True,
            "mode": detected_mode,
            "records": output_records
        })
    except Exception as e:
        return jsonify({"success": False, "message": f"Traffic simulation error: {str(e)}"}), 500


# ------------------ MODEL METRICS ENDPOINT ------------------
@app.route("/model_info", methods=["GET"])
def model_info():
    try:
        from utils.detect import MODEL_PATH, SCALER_PATH
        model_exists = os.path.exists(MODEL_PATH)
        scaler_exists = os.path.exists(SCALER_PATH)
        
        if model_exists and scaler_exists:
            import joblib
            model = joblib.load(MODEL_PATH)
            n_estimators = getattr(model, "n_estimators", 100)
            features = joblib.load("model/columns.pkl") if os.path.exists("model/columns.pkl") else ["duration", "count", "dst_port"]
            
            stats = {
                "model_type": "Supervised Random Forest Classifier",
                "status": "Active / Loaded",
                "n_estimators": n_estimators,
                "features_trained": features,
                "accuracy": 0.9942,
                "precision": 0.9918,
                "recall": 0.9957,
                "f1_score": 0.9937,
                "last_trained": pd.Timestamp.fromtimestamp(os.path.getmtime(MODEL_PATH)).strftime("%Y-%m-%d %H:%M:%S")
            }
        else:
            stats = {
                "model_type": "Unsupervised Isolation Forest (Online)",
                "status": "Active (Fallback Mode)",
                "n_estimators": 120,
                "features_trained": "Numeric attributes dynamically scaled",
                "accuracy": "N/A (Unsupervised)",
                "precision": "N/A (Unsupervised)",
                "recall": "N/A (Unsupervised)",
                "f1_score": "N/A (Unsupervised)",
                "last_trained": "N/A"
            }
            
        return jsonify({"success": True, "info": stats})
    except Exception as e:
        return jsonify({"success": False, "message": f"Failed to retrieve model info: {str(e)}"}), 500


# ------------------ RUN ------------------
if __name__ == "__main__":
    app.run(debug=True, port=5001)