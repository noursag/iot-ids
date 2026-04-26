

import glob
import pathlib
import pandas as pd

RAW_DIR     = pathlib.Path("data/raw")
PROCESSED_DIR = pathlib.Path("data/processed")

FILE_MAP = {
    # Benign
    "Benign":                  "data/raw/BenignTraffic*.pcap.csv",

    # DDoS
    "DDoS-ACK_Fragmentation":  "data/raw/DDoS-ACK_Fragmentation*.pcap.csv",
    "DDoS-HTTP_Flood":         "data/raw/DDoS-HTTP_Flood*.pcap.csv",
    "DDoS-ICMP_Flood":         "data/raw/DDoS-ICMP_Flood*.pcap.csv",
    "DDoS-ICMP_Fragmentation": "data/raw/DDoS-ICMP_Fragmentation*.pcap.csv",
    "DDoS-PSHACK_Flood":       "data/raw/DDoS-PSHACK_FLOOD*.pcap.csv",
    "DDoS-RSTFIN_Flood":       "data/raw/DDoS-RSTFINFLOOD*.pcap.csv",
    "DDoS-SlowLoris":          "data/raw/DDoS-SlowLoris*.pcap.csv",
    "DDoS-SYN_Flood":          "data/raw/DDoS-SYN_Flood*.pcap.csv",
    "DDoS-SynonymousIP_Flood": "data/raw/DDoS-SynonymousIP_Flood*.pcap.csv",
    "DDoS-TCP_Flood":          "data/raw/DDoS-TCP_Flood*.pcap.csv",
    "DDoS-UDP_Flood":          "data/raw/DDoS-UDP_Flood*.pcap.csv",
    "DDoS-UDP_Fragmentation":  "data/raw/DDoS-UDP_Fragmentation*.pcap.csv",

    # DoS
    "DoS-HTTP_Flood":          "data/raw/DoS-HTTP_Flood*.pcap.csv",
    "DoS-SYN_Flood":           "data/raw/DoS-SYN_Flood*.pcap.csv",
    "DoS-TCP_Flood":           "data/raw/DoS-TCP_Flood*.pcap.csv",
    "DoS-UDP_Flood":           "data/raw/DoS-UDP_Flood*.pcap.csv",

    # Mirai
    "Mirai-greeth_flood":      "data/raw/Mirai-greeth_flood*.pcap.csv",
    "Mirai-greip_flood":       "data/raw/Mirai-greip_flood*.pcap.csv",
    "Mirai-udpplain":          "data/raw/Mirai-udpplain*.pcap.csv",

    # Recon
    "Recon-HostDiscovery":     "data/raw/Recon-HostDiscovery*.pcap.csv",
    "Recon-OSScan":            "data/raw/Recon-OSScan*.pcap.csv",
    "Recon-PingSweep":         "data/raw/Recon-PingSweep*.pcap.csv",
    "Recon-PortScan":          "data/raw/Recon-PortScan*.pcap.csv",

    # Web attacks
    "BrowserHijacking":        "data/raw/BrowserHijacking*.pcap.csv",
    "CommandInjection":        "data/raw/CommandInjection*.pcap.csv",
    "DNS_Spoofing":            "data/raw/DNS_Spoofing*.pcap.csv",
    "SqlInjection":            "data/raw/SqlInjection*.pcap.csv",
    "Uploading_Attack":        "data/raw/Uploading_Attack*.pcap.csv",
    "VulnerabilityScan":       "data/raw/VulnerabilityScan*.pcap.csv",
    "XSS":                     "data/raw/XSS*.pcap.csv",

    # Other
    "Backdoor_Malware":        "data/raw/Backdoor_Malware*.pcap.csv",
    "DictionaryBruteForce":    "data/raw/DictionaryBruteForce*.pcap.csv",
    "MITM-ArpSpoofing":        "data/raw/MITM-ArpSpoofing*.pcap.csv",
}


N_PER_CLASS_MAP = {
    "Benign": 700_000,
    "default": 10_000,
}

def load_subset(file_map=FILE_MAP,
                n_per_class_map=None,
                random_state=42):
    if n_per_class_map is None:
     n_per_class_map = N_PER_CLASS_MAP

    dfs = []
    for label, pattern in file_map.items():
        files = sorted(glob.glob(pattern))
        if not files:
            print(f"  ⚠  No files found for: {label}")
            continue

        n = n_per_class_map.get(label, n_per_class_map["default"])

        chunks = []
        for f in files:
            chunk = pd.read_csv(f)
            chunks.append(chunk)
            if sum(len(c) for c in chunks) >= n * 2:
                break

        combined = pd.concat(chunks, ignore_index=True)
        sample = combined.sample(n=min(n, len(combined)),
                                 random_state=random_state)
        sample = sample.copy()
        sample["label"] = label
        dfs.append(sample)
        print(f"  loaded {len(sample):,}/{n:,} rows from {len(chunks)} file(s)  →  {label}")

    data = pd.concat(dfs, ignore_index=True)
    return data.sample(frac=1, random_state=random_state).reset_index(drop=True)




def validate_schema(df: pd.DataFrame) -> None:
    print("\n── Schema ──────────────────────────────")
    print(df.dtypes.to_string())
    non_numeric = [c for c in df.select_dtypes(exclude="number").columns
                   if c != "label"]
    if non_numeric:
        print(f"\n⚠  Non-numeric columns: {non_numeric}")
    else:
        print("\n✓  All feature columns are numeric")


def check_nulls(df: pd.DataFrame, threshold: float = 0.30) -> list:
    null_rate = df.isnull().mean().sort_values(ascending=False)
    high_null = null_rate[null_rate > threshold]
    print("\n── Null rates (top 20) ─────────────────")
    print(null_rate.head(20).to_string())
    if not high_null.empty:
        print(f"\n⚠  Columns with >{threshold:.0%} nulls: {high_null.index.tolist()}")
    else:
        print(f"\n✓  No columns exceed {threshold:.0%} null threshold")
    return high_null.index.tolist()


def report_class_balance(df: pd.DataFrame,
                          label_col: str = "label") -> pd.DataFrame:
    counts = df[label_col].value_counts()
    shares = df[label_col].value_counts(normalize=True).round(4)
    summary = pd.DataFrame({"count": counts, "share": shares})
    print("\n── Class balance ───────────────────────")
    print(summary.to_string())
    ratio = shares.max() / shares.min()
    print(f"\n  Imbalance ratio: {ratio:.1f}×")
    if ratio > 10:
        print("  ⚠  High imbalance — use class_weight='balanced' during training")
    return summary


def drop_bad_columns(df: pd.DataFrame,
                     high_null_cols: list) -> pd.DataFrame:
    to_drop = set(high_null_cols)
    for col in df.select_dtypes(include="number").columns:
        if col == "label":
            continue
        if df[col].nunique() <= 1:
            to_drop.add(col)
            print(f"  dropping constant column: {col}")
        elif df[col].nunique() == len(df):
            to_drop.add(col)
            print(f"  dropping identifier column: {col}")
    df = df.drop(columns=list(to_drop), errors="ignore")
    print(f"\n✓  Kept {len(df.columns)} columns after cleanup")
    return df