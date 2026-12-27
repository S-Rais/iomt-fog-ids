# Datasets

Generated synthetic data goes to `data/synthetic/` (`iomt-ids synth`). Real datasets go here:

```
data/
├── ciciomt2024/            CIC_IoMT_2024_WiFi_MQTT — IEEE DataPort doi:10.21227/tq0p-ag21
│   └── WiFi_and_MQTT/attacks/csv/{train,test}/*.csv     (official layout; any layout works)
└── iomtind2026/            IoMT-IND2026 — IEEE DataPort doi:10.21227/4kth-1953
    └── original_data_iot.csv
```

Labels for CICIoMT2024 are taken from the file names (e.g. `TCP_IP-DDoS-SYN1_train.pcap.csv` → DDOS,
`MQTT-DoS-Publish_Flood_train.pcap.csv` → MQTT). The mapping is in `src/iomt_ids/labels.py`.
Dataset files are not committed to Git (see `.gitignore`); cite both DOIs when you use them.
