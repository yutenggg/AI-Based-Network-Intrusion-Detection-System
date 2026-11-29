import json
import joblib
import numpy as np
import pandas as pd
import xlsxwriter
import os
import tempfile
import uuid

from collections import Counter
from pathlib import Path

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

BATCH_SIZE = 50000
RECORDS_PER_PAGE = 20

# Behaviour-based SYN scan thresholds.
SYN_SCAN_WINDOW_SECONDS = 60
MIN_SYN_ONLY_FLOWS = 8
MIN_UNIQUE_DESTINATION_PORTS = 5

# Behaviour-based SYN-RST scan thresholds.
MIN_SYN_RST_UNIQUE_DESTINATION_PORTS = 4
MAX_SYN_RST_FLOW_DURATION = 5000

DETECTION_SESSIONS = {}

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "xgboost_model.pkl"
ENCODER_PATH = BASE_DIR / "model" / "label_encoder.pkl"
MAPPING_PATH = BASE_DIR / "model" / "label_mapping.json"
FEATURE_PATH = BASE_DIR / "training" / "selected_feature.json"

print("Loading AI-Based Network Intrusion Detection System...")

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

with open(MAPPING_PATH, "r", encoding="utf-8") as file:
    label_mapping = json.load(file)

with open(FEATURE_PATH, "r", encoding="utf-8") as file:
    feature_data = json.load(file)

SELECTED_FEATURES = feature_data["features"]
MODEL_FEATURES = model.get_booster().feature_names

if set(SELECTED_FEATURES) != set(MODEL_FEATURES):
    raise ValueError("Selected features do not match model features.")

FEATURES = MODEL_FEATURES
CLASS_NAMES = [str(label) for label in label_encoder.classes_]

# CICFlowMeter Java column names -> model feature names.
JAVA_COLUMN_ALIASES = {
    "Destination Port": "Dst Port",
    "Total Fwd Packets": "Total Fwd Packet",
    "Total Backward Packets": "Total Bwd packets",
    "Total Length of Fwd Packets": "Total Length of Fwd Packet",
    "Total Length of Bwd Packets": "Total Length of Bwd Packet",
    "Min Packet Length": "Packet Length Min",
    "Max Packet Length": "Packet Length Max",
    "Avg Fwd Segment Size": "Fwd Segment Size Avg",
    "Avg Bwd Segment Size": "Bwd Segment Size Avg",
    "Fwd Header Length.1": "Fwd Header Length",
    "Init_Win_bytes_forward": "FWD Init Win Bytes",
    "Init_Win_bytes_backward": "Bwd Init Win Bytes",
    "act_data_pkt_fwd": "Fwd Act Data Pkts",
    "min_seg_size_forward": "Fwd Seg Size Min"
}

WEB_BRUTE_FORCE = next(
    (name for name in CLASS_NAMES if "Brute Force" in name),
    "Web Attack - Brute Force"
)
WEB_SQL_INJECTION = next(
    (name for name in CLASS_NAMES if "Sql Injection" in name),
    "Web Attack - Sql Injection"
)
WEB_XSS = next(
    (name for name in CLASS_NAMES if "XSS" in name),
    "Web Attack - XSS"
)

RISK_LEVELS = {
    "BENIGN": "Low",
    "Bot": "High",
    "DDoS": "Critical",
    "DoS GoldenEye": "Critical",
    "DoS Hulk": "Critical",
    "DoS Slowhttptest": "High",
    "DoS slowloris": "High",
    "FTP-Patator": "High",
    "Heartbleed": "Critical",
    "Infiltration": "Critical",
    "PortScan": "Medium",
    "SSH-Patator": "High",
    WEB_BRUTE_FORCE: "High",
    WEB_SQL_INJECTION: "Critical",
    WEB_XSS: "High",
    "Not Evaluated": "Unknown"
}

RECOMMENDATIONS = {
    "BENIGN": "No immediate action required. Continue monitoring network traffic.",
    "Bot": "Investigate the affected device and check for botnet activity.",
    "DDoS": "Apply traffic filtering and rate limiting to reduce excessive traffic.",
    "DoS GoldenEye": "Investigate abnormal connection requests and block suspicious sources.",
    "DoS Hulk": "Apply rate limiting and block suspicious traffic sources.",
    "DoS Slowhttptest": "Review suspicious slow connections and configure connection timeouts.",
    "DoS slowloris": "Limit incomplete connections and review server connection settings.",
    "FTP-Patator": "Block suspicious login attempts and enforce stronger authentication.",
    "Heartbleed": "Check affected systems and update vulnerable OpenSSL versions.",
    "Infiltration": "Isolate the affected device and investigate suspicious network activity.",
    "PortScan": "Review scanned ports and restrict unnecessary network services.",
    "SSH-Patator": "Block suspicious login attempts and enable stronger SSH authentication.",
    WEB_BRUTE_FORCE: "Apply account lockout policies and strengthen authentication.",
    WEB_SQL_INJECTION: "Review application inputs and implement parameterized queries.",
    WEB_XSS: "Validate and sanitize user inputs to prevent script injection.",
    "Not Evaluated": "Insufficient valid model features or scan evidence. Review the original traffic capture."
}


def detect_syn_portscan_behaviour(df):
    required = [
        "Src IP", "Dst IP", "Src Port", "Dst Port", "Timestamp",
        "SYN Flag Count", "ACK Flag Count", "RST Flag Count",
        "FIN Flag Count", "Total Fwd Packet", "Total Bwd packets",
        "Flow Duration", "Total Length of Fwd Packet",
        "Total Length of Bwd Packet"
    ]

    if any(column not in df.columns for column in required):
        return set()

    numeric_columns = [
        "Src Port", "Dst Port", "SYN Flag Count", "ACK Flag Count",
        "RST Flag Count", "FIN Flag Count", "Total Fwd Packet",
        "Total Bwd packets", "Flow Duration",
        "Total Length of Fwd Packet",
        "Total Length of Bwd Packet"
    ]

    numeric = {
        column: pd.to_numeric(df[column], errors="coerce")
        for column in numeric_columns
    }

    timestamps = pd.to_datetime(
        df["Timestamp"].astype(str).str.strip(),
        format="%d/%m/%Y %I:%M:%S %p",
        errors="coerce"
    )

    fallback = timestamps.isna()
    if fallback.any():
        timestamps.loc[fallback] = pd.to_datetime(
            df.loc[fallback, "Timestamp"],
            errors="coerce",
            dayfirst=True
        )

    valid_time = timestamps.notna()
    detected = set()

    # Rule 1: Original SYN-only PortScan detection.
    syn_only_mask = (
        (numeric["SYN Flag Count"] >= 1) &
        (numeric["ACK Flag Count"] == 0) &
        (numeric["Total Fwd Packet"] == 1) &
        (numeric["Total Bwd packets"] == 0) &
        (numeric["Flow Duration"] == 0) &
        numeric["Dst Port"].notna() &
        valid_time
    )

    syn_positions = np.flatnonzero(syn_only_mask.to_numpy())

    if len(syn_positions) >= MIN_SYN_ONLY_FLOWS:
        work = pd.DataFrame({
            "position": syn_positions,
            "src": df.iloc[syn_positions]["Src IP"].astype(str).str.strip().to_numpy(),
            "dst": df.iloc[syn_positions]["Dst IP"].astype(str).str.strip().to_numpy(),
            "port": numeric["Dst Port"].iloc[syn_positions].to_numpy(),
            "timestamp": timestamps.iloc[syn_positions].to_numpy()
        })

        for _, group in work.groupby(["src", "dst"], sort=False):
            group = group.sort_values("timestamp")
            rows = group.to_dict("records")
            left = 0
            port_counts = Counter()

            for right in range(len(rows)):
                port = int(rows[right]["port"])
                port_counts[port] += 1

                while (
                    pd.Timestamp(rows[right]["timestamp"]) -
                    pd.Timestamp(rows[left]["timestamp"])
                ).total_seconds() > SYN_SCAN_WINDOW_SECONDS:
                    old_port = int(rows[left]["port"])
                    port_counts[old_port] -= 1
                    if port_counts[old_port] <= 0:
                        del port_counts[old_port]
                    left += 1

                if (
                    right - left + 1 >= MIN_SYN_ONLY_FLOWS and
                    len(port_counts) >= MIN_UNIQUE_DESTINATION_PORTS
                ):
                    for item in rows[left:right + 1]:
                        detected.add(int(item["position"]))

    # Rule 2: Short SYN-RST probes across multiple destination ports.
    syn_rst_mask = (
        (numeric["SYN Flag Count"] >= 1) &
        (numeric["RST Flag Count"] >= 1) &
        (numeric["FIN Flag Count"] == 0) &
        (numeric["Flow Duration"] <= MAX_SYN_RST_FLOW_DURATION) &
        (numeric["Total Length of Fwd Packet"] == 0) &
        (numeric["Total Length of Bwd Packet"] == 0) &
        numeric["Src Port"].notna() &
        numeric["Dst Port"].notna() &
        valid_time
    )

    rst_positions = np.flatnonzero(syn_rst_mask.to_numpy())

    if len(rst_positions) >= MIN_SYN_RST_UNIQUE_DESTINATION_PORTS:
        rst_work = pd.DataFrame({
            "position": rst_positions,
            "src": df.iloc[rst_positions]["Src IP"].astype(str).str.strip().to_numpy(),
            "dst": df.iloc[rst_positions]["Dst IP"].astype(str).str.strip().to_numpy(),
            "src_port": numeric["Src Port"].iloc[rst_positions].to_numpy(),
            "dst_port": numeric["Dst Port"].iloc[rst_positions].to_numpy(),
            "timestamp": timestamps.iloc[rst_positions].to_numpy()
        })

        for _, group in rst_work.groupby(
            ["src", "dst", "src_port"], sort=False
        ):
            group = group.sort_values("timestamp")
            rows = group.to_dict("records")

            for left in range(len(rows)):
                window = [
                    item for item in rows[left:]
                    if (
                        pd.Timestamp(item["timestamp"]) -
                        pd.Timestamp(rows[left]["timestamp"])
                    ).total_seconds() <= SYN_SCAN_WINDOW_SECONDS
                ]

                unique_ports = {
                    int(item["dst_port"]) for item in window
                }

                if len(unique_ports) >= MIN_SYN_RST_UNIQUE_DESTINATION_PORTS:
                    for item in window:
                        detected.add(int(item["position"]))

    return detected


def build_model_input(df):
    total = len(df)
    X = pd.DataFrame(
        np.nan,
        index=np.arange(total),
        columns=FEATURES,
        dtype=np.float32
    )

    for feature in FEATURES:
        source_column = feature

        if source_column not in df.columns:
            source_column = JAVA_COLUMN_ALIASES.get(feature, feature)

        if source_column in df.columns:
            X[feature] = pd.to_numeric(
                df[source_column],
                errors="coerce"
            ).astype(np.float32).to_numpy()

    return X


def generate_result_page(session, page, per_page):
    all_results = session["results"]
    total_records = len(all_results)

    total_pages = max(
        1,
        (total_records + per_page - 1) // per_page
    )

    page = max(1, min(page, total_pages))
    start_index = (page - 1) * per_page
    end_index = min(start_index + per_page, total_records)

    return {
        "results": all_results[start_index:end_index],
        "page": page,
        "total_pages": total_pages,
        "total_records": total_records
    }


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "status": "error",
        "message": "Uploaded file is too large. Maximum file size is 200 MB."
    }), 413


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "AI-Based Network Intrusion Detection System API is running."
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "success",
        "model_loaded": True,
        "number_of_features": len(FEATURES),
        "number_of_classes": len(label_encoder.classes_),
        "hybrid_detection_enabled": True,
        "behaviour_detection": {
            "type": "Hybrid SYN-only and SYN-RST PortScan",
            "window_seconds": SYN_SCAN_WINDOW_SECONDS,
            "minimum_flows": MIN_SYN_ONLY_FLOWS,
            "minimum_unique_destination_ports": MIN_UNIQUE_DESTINATION_PORTS
        }
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({
                "status": "error",
                "message": "No CSV file was uploaded."
            }), 400

        file = request.files["file"]

        if not file.filename:
            return jsonify({
                "status": "error",
                "message": "No file was selected."
            }), 400

        if not file.filename.lower().endswith(".csv"):
            return jsonify({
                "status": "error",
                "message": "Please upload a CSV file."
            }), 400

        df = pd.read_csv(file, low_memory=False)

        if df.empty:
            return jsonify({
                "status": "error",
                "message": "The uploaded CSV file is empty."
            }), 400

        df.columns = df.columns.astype(str).str.strip()
        total_records = len(df)

        # Behaviour analysis is independent of model feature validity.
        behaviour_positions = detect_syn_portscan_behaviour(df)

        X = build_model_input(df)
        finite_mask = np.isfinite(X.to_numpy()).all(axis=1)

        # Rows identified by the behaviour detector are not double-counted
        # as XGBoost predictions.
        model_positions = [
            i for i in range(total_records)
            if finite_mask[i] and i not in behaviour_positions
        ]

        results = [{
            "row": i + 1,
            "attack_type": "Not Evaluated",
            "detection_method": "Not Evaluated",
            "risk_level": "Unknown",
            "confidence_score": None,
            "recommendation": RECOMMENDATIONS["Not Evaluated"]
        } for i in range(total_records)]

        for i in behaviour_positions:
            results[i] = {
                "row": i + 1,
                "attack_type": "PortScan",
                "detection_method": "Behaviour-based",
                "risk_level": RISK_LEVELS["PortScan"],
                "confidence_score": None,
                "recommendation": (
                    "Port-scan behaviour was detected across multiple "
                    "destination ports within the configured time window. "
                    "Review the source device and restrict unnecessary services."
                )
            }

        # XGBoost inference in batches.
        for start in range(0, len(model_positions), BATCH_SIZE):
            batch_positions = model_positions[start:start + BATCH_SIZE]
            batch = X.iloc[batch_positions]

            batch_predictions = model.predict(batch).astype(int)
            batch_probabilities = model.predict_proba(batch)
            batch_confidences = np.max(batch_probabilities, axis=1) * 100

            for offset, encoded_label in enumerate(batch_predictions):
                original_position = batch_positions[offset]
                attack_type = str(label_encoder.classes_[encoded_label])

                results[original_position] = {
                    "row": original_position + 1,
                    "attack_type": attack_type,
                    "detection_method": "XGBoost",
                    "risk_level": RISK_LEVELS.get(attack_type, "Unknown"),
                    "confidence_score": round(
                        float(batch_confidences[offset]), 2
                    ),
                    "recommendation": RECOMMENDATIONS.get(
                        attack_type,
                        "Investigate the detected network activity."
                    )
                }

        attack_summary = dict(Counter(
            result["attack_type"] for result in results
        ))

        detection_method_summary = dict(Counter(
            result["detection_method"] for result in results
        ))

        normal_records = attack_summary.get("BENIGN", 0)
        not_evaluated_records = attack_summary.get("Not Evaluated", 0)
        detected_attacks = (
            total_records - normal_records - not_evaluated_records
        )

        behaviour_records = detection_method_summary.get("Behaviour-based", 0)
        model_evaluated_records = detection_method_summary.get("XGBoost", 0)


        # Evaluate both XGBoost and Behaviour-based records
        # using independently verified Ground Truth.
        metrics = None
        ground_truth_available = False
        metric_records = 0
        excluded_ground_truth_records = 0
        behaviour_ground_truth_records = 0
        excluded_behaviour_ground_truth_records = 0

        ground_truth_column = (
            "Ground Truth" if "Ground Truth" in df.columns else "Label"
        )

        if ground_truth_column in df.columns:
            gt_values = (
                df[ground_truth_column]
                .astype(str)
                .str.strip()
            )

            valid_labels = {
                str(label).strip() for label in label_encoder.classes_
            }

            valid_gt_mask = gt_values.isin(valid_labels).to_numpy()
            ground_truth_available = bool(valid_gt_mask.any())

            # Find verified XGBoost records.
            valid_model_positions = [
                position
                for position in model_positions
                if valid_gt_mask[position]
            ]

            # Find verified Behaviour-based records.
            valid_behaviour_positions = [
                position
                for position in behaviour_positions
                if valid_gt_mask[position]
            ]

            behaviour_ground_truth_records = len(
                valid_behaviour_positions
            )

            excluded_behaviour_ground_truth_records = (
                len(behaviour_positions)
                - behaviour_ground_truth_records
            )

            # Combine both detection methods for evaluation.
            valid_positions = sorted(
                valid_model_positions + valid_behaviour_positions
            )

            metric_records = len(valid_positions)

            excluded_ground_truth_records = (
                len(model_positions)
                + len(behaviour_positions)
                - metric_records
            )

            if metric_records:
                y_true = gt_values.iloc[
                    valid_positions
                ].to_numpy()

                y_pred = np.array([
                    results[position]["attack_type"]
                    for position in valid_positions
                ])

                metrics = {
                    "accuracy": round(
                        float(accuracy_score(y_true, y_pred)), 4
                    ),
                    "precision": round(
                        float(precision_score(
                            y_true, y_pred,
                            average="macro", zero_division=0
                        )), 4
                    ),
                    "recall": round(
                        float(recall_score(
                            y_true, y_pred,
                            average="macro", zero_division=0
                        )), 4
                    ),
                    "macro_f1": round(
                        float(f1_score(
                            y_true, y_pred,
                            average="macro", zero_division=0
                        )), 4
                    )
                }

        DETECTION_SESSIONS.clear()
        session_id = str(uuid.uuid4())

        DETECTION_SESSIONS[session_id] = {
            "results": results,
            "attack_summary": attack_summary,
            "detection_method_summary": detection_method_summary,
            "total_records": total_records,
            "normal_records": normal_records,
            "detected_attacks": detected_attacks,
            "not_evaluated_records": not_evaluated_records,
            "behaviour_records": behaviour_records,
            "model_evaluated_records": model_evaluated_records,
            "metrics": metrics,
            "ground_truth_available": ground_truth_available,
            "metric_records": metric_records,
"excluded_ground_truth_records": excluded_ground_truth_records,
"behaviour_ground_truth_records": behaviour_ground_truth_records,
"excluded_behaviour_ground_truth_records": excluded_behaviour_ground_truth_records
        }

        first_page = generate_result_page(
            DETECTION_SESSIONS[session_id],
            1,
            RECORDS_PER_PAGE
        )

        return jsonify({
            "status": "success",
            "session_id": session_id,
            "total_records": total_records,
            "normal_records": normal_records,
            "detected_attacks": detected_attacks,
            "not_evaluated_records": not_evaluated_records,
            "behaviour_based_records": behaviour_records,
            "model_evaluated_records": model_evaluated_records,
            "attack_summary": attack_summary,
            "detection_method_summary": detection_method_summary,
            "ground_truth_available": ground_truth_available,
            "metrics": metrics,
            "metric_records": metric_records,
"excluded_ground_truth_records": excluded_ground_truth_records,
"behaviour_ground_truth_records": behaviour_ground_truth_records,
"excluded_behaviour_ground_truth_records": excluded_behaviour_ground_truth_records,
"results": first_page["results"],
            "page": first_page["page"],
            "total_pages": first_page["total_pages"]
        })

    except Exception as error:
        print("Prediction error:", str(error))
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 500


@app.route("/results/<session_id>", methods=["GET"])
def get_results(session_id):
    try:
        session = DETECTION_SESSIONS.get(session_id)

        if session is None:
            return jsonify({
                "status": "error",
                "message": "Detection session not found. Please upload the CSV again."
            }), 404

        page = request.args.get("page", default=1, type=int)
        per_page = request.args.get(
            "per_page",
            default=RECORDS_PER_PAGE,
            type=int
        )

        if per_page < 1 or per_page > 100:
            per_page = RECORDS_PER_PAGE

        page_data = generate_result_page(session, page, per_page)

        return jsonify({
            "status": "success",
            **page_data
        })

    except Exception as error:
        print("Results pagination error:", str(error))
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 500


@app.route("/download-report", methods=["POST"])
def download_report():
    temp_path = None

    try:
        data = request.get_json(silent=True) or {}
        session_id = data.get("session_id")
        session = DETECTION_SESSIONS.get(session_id)

        if session is None:
            return jsonify({
                "status": "error",
                "message": "Detection session not found. Please upload the CSV again."
            }), 404

        results = session["results"]
        total_records = session["total_records"]
        normal_records = session["normal_records"]
        detected_attacks = session["detected_attacks"]
        not_evaluated_records = session["not_evaluated_records"]
        attack_summary = session["attack_summary"]
        method_summary = session["detection_method_summary"]

        temp_file = tempfile.NamedTemporaryFile(
            suffix=".xlsx",
            delete=False
        )
        temp_path = temp_file.name
        temp_file.close()

        workbook = xlsxwriter.Workbook(
            temp_path,
            {"constant_memory": True}
        )

        header_format = workbook.add_format({
            "bold": True,
            "font_color": "white",
            "bg_color": "#1F4E78",
            "align": "center",
            "valign": "vcenter"
        })
        center_format = workbook.add_format({"align": "center"})

        summary_sheet = workbook.add_worksheet("Detection Summary")
        summary_sheet.write_row(
            0, 0,
            ["Detection Summary", "Records", "Percentage"],
            header_format
        )

        summary_rows = [
            ("Total Records", total_records),
            ("BENIGN (Normal Traffic)", normal_records),
            ("Detected Attacks", detected_attacks),
            ("Not Evaluated", not_evaluated_records)
        ]

        for row, (name, count) in enumerate(summary_rows, start=1):
            percentage = count / total_records * 100 if total_records else 0
            summary_sheet.write_row(
                row, 0, [name, count, percentage], center_format
            )

        summary_sheet.write_row(
            6, 0,
            ["Detection Method", "Records", "Percentage"],
            header_format
        )

        for row, (method, count) in enumerate(
            sorted(method_summary.items()),
            start=7
        ):
            percentage = count / total_records * 100 if total_records else 0
            summary_sheet.write_row(
                row, 0, [method, count, percentage], center_format
            )

        attack_start = 7 + len(method_summary) + 1
        summary_sheet.write_row(
            attack_start, 0,
            ["Attack Type", "Records", "Percentage"],
            header_format
        )

        for row, (attack, count) in enumerate(
            sorted(
                attack_summary.items(),
                key=lambda item: item[1],
                reverse=True
            ),
            start=attack_start + 1
        ):
            percentage = count / total_records * 100 if total_records else 0
            summary_sheet.write_row(
                row, 0, [attack, count, percentage], center_format
            )

        summary_sheet.set_column("A:A", 36)
        summary_sheet.set_column("B:C", 18)

        chart = workbook.add_chart({"type": "pie"})
        chart.add_series({
            "name": "Normal Traffic vs Detected Attacks",
            "categories": ["Detection Summary", 2, 0, 3, 0],
            "values": ["Detection Summary", 2, 1, 3, 1],
            "data_labels": {
                "percentage": True,
                "leader_lines": True
            }
        })
        chart.set_title({"name": "Normal Traffic vs Detected Attacks"})
        summary_sheet.insert_chart("E2", chart)

        # Model Evaluation
        evaluation_sheet = workbook.add_worksheet("Model Evaluation")

        evaluation_sheet.write_row(
            0, 0,
            ["Evaluation Metric", "Value"],
            header_format
        )

        percentage_format = workbook.add_format({
            "num_format": "0.00%",
            "align": "center"
        })

        metrics = session.get("metrics") or {}

        evaluation_rows = [
            ("Records included in evaluation",
             session.get("metric_records", 0), "records"),
            ("Excluded (Unknown Ground Truth)",
             session.get("excluded_ground_truth_records", 0), "records"),
            ("Accuracy", metrics.get("accuracy"), "percentage"),
            ("Macro Precision", metrics.get("precision"), "percentage"),
            ("Macro Recall", metrics.get("recall"), "percentage"),
            ("Macro F1 Score", metrics.get("macro_f1"), "percentage")
        ]

        for row, (name, value, value_type) in enumerate(
            evaluation_rows, start=1
        ):
            evaluation_sheet.write(row, 0, name)

            if value is None:
                evaluation_sheet.write(row, 1, "N/A", center_format)
            elif value_type == "percentage":
                evaluation_sheet.write_number(
                    row, 1, float(value), percentage_format
                )
            else:
                evaluation_sheet.write_number(
                    row, 1, value, center_format
                )

        evaluation_sheet.write(
            8, 0, "Evaluation Basis"
        )
        evaluation_sheet.write(
            8, 1,
            "All detection methods with independently verified "
            "Ground Truth. Unknown labels are excluded."
        )

        evaluation_sheet.set_column("A:A", 38)
        evaluation_sheet.set_column("B:B", 75)

        result_sheet = workbook.add_worksheet("Detection Results")
        result_sheet.write_row(
            0, 0,
            [
                "Row",
                "Attack Type",
                "Detection Method",
                "Risk Level",
                "Confidence Score (%)",
                "Security Recommendation"
            ],
            header_format
        )

        result_sheet.freeze_panes(1, 0)
        result_sheet.set_column("A:A", 10)
        result_sheet.set_column("B:B", 26)
        result_sheet.set_column("C:C", 22)
        result_sheet.set_column("D:D", 16)
        result_sheet.set_column("E:E", 22)
        result_sheet.set_column("F:F", 85)

        for index, result in enumerate(results, start=1):
            confidence = result["confidence_score"]
            result_sheet.write_row(
                index, 0,
                [
                    result["row"],
                    result["attack_type"],
                    result["detection_method"],
                    result["risk_level"],
                    "N/A" if confidence is None else confidence,
                    result["recommendation"]
                ]
            )

        result_sheet.autofilter(0, 0, total_records, 5)
        workbook.close()

        response = send_file(
            temp_path,
            as_attachment=True,
            download_name="AI_IDS_Detection_Report.xlsx",
            mimetype=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            )
        )
        response.call_on_close(
            lambda: os.path.exists(temp_path) and os.remove(temp_path)
        )
        return response

    except Exception as error:
        print("Excel report error:", str(error))
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=True
    )
