"""TC-LBL / TC-CFG: label mapping and configuration validation."""
import pytest

from iomt_ids.config import ConfigError, load_config
from iomt_ids.labels import label_from_filename, map_iomtind_label


@pytest.mark.parametrize("name,cls", [
    ("Benign_train.pcap.csv", "BENIGN"),
    ("TCP_IP-DDoS-SYN1_train.pcap.csv", "DDOS"),
    ("TCP_IP-DoS-ICMP2_test.pcap.csv", "DOS"),
    ("MQTT-DDoS-Connect_Flood_train.pcap.csv", "MQTT"),      # MQTT wins over DDoS
    ("MQTT-DoS-Publish_Flood_test.pcap.csv", "MQTT"),
    ("MQTT-Malformed_Data_train.pcap.csv", "MQTT"),
    ("Recon-Port_Scan_train.pcap.csv", "RECON"),
    ("Recon-VulScan_test.pcap.csv", "RECON"),
    ("ARP_Spoofing_train.pcap.csv", "SPOOFING"),
])
def test_tc_lbl_01_filename_to_gateway_class(name, cls):
    assert label_from_filename(name)[0] == cls


def test_tc_lbl_02_ddos_not_mistaken_for_dos():
    assert label_from_filename("TCP_IP-DDoS-UDP3_train.pcap.csv")[0] == "DDOS"
    assert label_from_filename("TCP_IP-DoS-UDP3_train.pcap.csv")[0] == "DOS"


def test_tc_lbl_03_unknown_filename_rejected():
    with pytest.raises(ValueError):
        label_from_filename("something_else_train.csv")


@pytest.mark.parametrize("raw,cls", [("Normal", "BENIGN"), ("DoS", "DOS"), ("MITM", "MITM"), ("Botnet", "BOTNET")])
def test_tc_lbl_04_iomtind_labels(raw, cls):
    assert map_iomtind_label(raw) == cls


def test_tc_lbl_05_iomtind_unknown_label_rejected():
    with pytest.raises(ValueError):
        map_iomtind_label("Ransomware")


def test_tc_cfg_01_defaults_are_valid():
    cfg = load_config()
    assert cfg["monitor"]["theta_lo"] < cfg["monitor"]["theta_hi"]


def test_tc_cfg_02_project_yaml_loads():
    cfg = load_config("configs/gateway.yaml")
    assert cfg["gateway"]["latency_budget_ms"] == 100


@pytest.mark.parametrize("override", [
    {"monitor": {"theta_lo": 90, "theta_hi": 80}},          # inverted hysteresis band
    {"monitor": {"r_min": 40, "r_ok": 30}},
    {"response": {"alpha": 0}},
    {"response": {"K": 0}},
    {"response": {"tau": 1.5}},
    {"gateway": {"latency_budget_ms": 0}},
    {"fast_path": {"burst": 0}},
])
def test_tc_cfg_03_invalid_values_rejected(override):
    with pytest.raises(ConfigError):
        load_config(overrides=override)


def test_tc_cfg_04_missing_file_rejected(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


def test_tc_cfg_05_partial_override_keeps_other_defaults():
    cfg = load_config(overrides={"monitor": {"dwell_s": 2}})
    assert cfg["monitor"]["dwell_s"] == 2 and cfg["monitor"]["theta_hi"] == 80
