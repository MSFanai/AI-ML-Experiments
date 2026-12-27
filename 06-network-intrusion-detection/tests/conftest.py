import numpy as np
import pandas as pd
import pytest

from src.schema import FEATURES, TARGET


@pytest.fixture
def flows():
    # Independently constructed rows with one useful feature and a range of groups.
    frame = pd.DataFrame(0.0, index=range(90), columns=FEATURES)
    frame["proto"] = "udp"
    frame["service"] = "test"
    frame["flow_duration"] = np.arange(90) / 100
    frame["bwd_pkts_tot"] = np.arange(90) % 2
    frame[TARGET] = np.where(frame.bwd_pkts_tot == 1, "NMAP_FIN_SCAN", "MQTT_Publish")
    return frame
