import pandas as pd

df = pd.DataFrame({
    "Time": pd.date_range("2026-01-01", periods=10, freq="min"),
    "IP": ["192.0.2.1"]*4 + ["192.0.2.2"]*6,
    "Event": ["Failed"]*4 + ["Connect"]*6,
    "Port": [22]*4 + [21, 22, 23, 25, 80, 443]
})

failed = df[df["Event"] == "Failed"]
count = failed.groupby("IP").size()
ports = df.groupby("IP")["Port"].nunique()

print("Repeated Failures:", count[count > 3])
print("Port Scanning:", ports[ports > 5])

ips = count[count > 3].index.union(ports[ports > 5].index)
result = df[df["IP"].isin(ips)]

print(result)
result.to_csv("anomalies.csv", index=False)
