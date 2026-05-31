import pandas as pd

# 🎯 COMMON SCHEMA
TARGET_FEATURES = [
    "duration",
    "total_packets",
    "total_bytes",
    "packet_rate",
    "byte_rate",
    "avg_packet_size"
]

# ------------------ MAPPERS ------------------

def map_cicids(df):
    out = pd.DataFrame()

    out["duration"] = df.get("Flow Duration", 0)

    fwd = df.get("Total Fwd Packets", 0)
    bwd = df.get("Total Backward Packets", 0)

    out["total_packets"] = fwd + bwd

    bytes_fwd = df.get("Total Length of Fwd Packets", 0)
    bytes_bwd = df.get("Total Length of Bwd Packets", 0)

    out["total_bytes"] = bytes_fwd + bytes_bwd

    out["packet_rate"] = out["total_packets"] / (out["duration"] + 1e-6)
    out["byte_rate"] = out["total_bytes"] / (out["duration"] + 1e-6)

    out["avg_packet_size"] = out["total_bytes"] / (out["total_packets"] + 1e-6)

    return out


# ------------------ DETECTOR ------------------

def detect_dataset(df):
    cols = df.columns

    if "Flow Duration" in cols:
        return "cicids"

    return "unknown"


# ------------------ MAIN ENTRY ------------------

def map_features(df):
    df = df.copy()
    # Normalize column names to make mapping resilient
    clean_cols = {c: c.strip().lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=clean_cols)

    out = pd.DataFrame()

    # Map duration
    duration_candidates = ["flow_duration", "duration", "flowduration"]
    duration_col = next((c for c in duration_candidates if c in df.columns), None)
    if duration_col is not None:
        out["duration"] = df[duration_col]
    else:
        out["duration"] = 0

    # Map count (packets)
    count_candidates = ["total_fwd_packets", "count", "packets", "tot_fwd_pkts", "total_packets"]
    count_col = next((c for c in count_candidates if c in df.columns), None)
    if count_col is not None:
        out["count"] = df[count_col]
    else:
        out["count"] = 0

    # Map dst_port
    port_candidates = ["destination_port", "dst_port", "dest_port", "port"]
    port_col = next((c for c in port_candidates if c in df.columns), None)
    if port_col is not None:
        out["dst_port"] = df[port_col]
    else:
        out["dst_port"] = 0

    # Ensure everything is float/int type and fill NaNs
    out = out.fillna(0)
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors='coerce').fillna(0)

    return out[["duration", "count", "dst_port"]]