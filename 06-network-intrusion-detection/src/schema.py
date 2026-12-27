"""Explicit, ordered feature contract. No inferred target or identifier columns."""
import numpy as np
import pandas as pd

TARGET = "Attack_type"
LABELS = {
    "MQTT_Publish": 0, "Thing_Speak": 0, "Wipro_bulb": 0,
    "DOS_SYN_Hping": 1, "ARP_poisioning": 1, "NMAP_UDP_SCAN": 1,
    "NMAP_XMAS_TREE_SCAN": 1, "NMAP_OS_DETECTION": 1, "NMAP_TCP_scan": 1,
    "DDOS_Slowloris": 1, "Metasploit_Brute_Force_SSH": 1, "NMAP_FIN_SCAN": 1,
}
CATEGORICAL = ["proto", "service"]
PORTS = ["id.orig_p", "id.resp_p"]
SHORTCUTS = PORTS + CATEGORICAL
REDUCED = """
flow_duration fwd_pkts_tot bwd_pkts_tot fwd_data_pkts_tot bwd_data_pkts_tot
fwd_pkts_per_sec bwd_pkts_per_sec flow_pkts_per_sec down_up_ratio
fwd_header_size_tot fwd_header_size_min fwd_header_size_max
bwd_header_size_tot bwd_header_size_min bwd_header_size_max
flow_FIN_flag_count flow_SYN_flag_count flow_RST_flag_count fwd_PSH_flag_count
bwd_PSH_flag_count flow_ACK_flag_count fwd_URG_flag_count bwd_URG_flag_count
flow_CWR_flag_count flow_ECE_flag_count
fwd_pkts_payload.min fwd_pkts_payload.max fwd_pkts_payload.tot fwd_pkts_payload.avg fwd_pkts_payload.std
bwd_pkts_payload.min bwd_pkts_payload.max bwd_pkts_payload.tot bwd_pkts_payload.avg bwd_pkts_payload.std
flow_pkts_payload.min flow_pkts_payload.max flow_pkts_payload.tot flow_pkts_payload.avg flow_pkts_payload.std
fwd_iat.min fwd_iat.max fwd_iat.tot fwd_iat.avg fwd_iat.std
bwd_iat.min bwd_iat.max bwd_iat.tot bwd_iat.avg bwd_iat.std
flow_iat.min flow_iat.max flow_iat.tot flow_iat.avg flow_iat.std
payload_bytes_per_second fwd_subflow_pkts bwd_subflow_pkts fwd_subflow_bytes bwd_subflow_bytes
fwd_bulk_bytes bwd_bulk_bytes fwd_bulk_packets bwd_bulk_packets fwd_bulk_rate bwd_bulk_rate
active.min active.max active.tot active.avg active.std idle.min idle.max idle.tot idle.avg idle.std
fwd_init_window_size bwd_init_window_size fwd_last_window_size
""".split()
FEATURES = SHORTCUTS + REDUCED
NUMERIC = PORTS + REDUCED


def encode(categories):
    codes = categories.map(LABELS)
    if codes.isna().any():
        bad = categories[codes.isna()].unique()[:5]
        raise ValueError(f"Unknown or missing Attack_type: {bad}. Verify before training.")
    return codes.to_numpy(dtype=int)


def check_columns(columns, expected=FEATURES):
    names = list(columns)
    if len(names) != len(set(names)):
        raise ValueError("Duplicate headers or keys")
    if names != expected:
        missing = sorted(set(expected) - set(names))
        extra = sorted(set(names) - set(expected))
        raise ValueError(f"Check column order and spelling. Missing {missing}, extra {extra}")


def validate(frame, *, inference=False):
    check_columns(frame.columns)
    if frame.empty:
        raise ValueError("Expected at least one flow")
    for col in NUMERIC:
        values = frame[col]
        if values.dtype.kind not in "iuf" or np.isinf(values).any():
            raise ValueError(f"{col} requires finite numbers")
        if inference and (values.isna().any() or (values.abs() > np.finfo('float32').max).any()):
            raise ValueError(f"{col} requires finite numbers within float32 range")
        if col in PORTS and not values.dropna().between(0, 65535).all():
            raise ValueError(f"{col} must be a port from 0 to 65535")
        if col in PORTS and (values.dropna() % 1 != 0).any():
            raise ValueError(f"{col} must be an integer port")
    for col in CATEGORICAL:
        values = frame[col] if inference else frame[col].dropna()
        if not values.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f"{col} requires nonempty text")
