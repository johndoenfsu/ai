import re

text = """Emotet detected at 192.0.2.1
https://example.test CVE-2024-12345
0123456789abcdef0123456789abcdef"""

text = " ".join(text.split())

patterns = {
    "IP": r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
    "Domain": r'[\w.-]+\.[a-zA-Z]{2,}',
    "URL": r'https?://\S+',
    "Hash": r'\b(?:[a-fA-F0-9]{32}|[a-fA-F0-9]{40}|[a-fA-F0-9]{64})\b',
    "CVE": r'CVE-\d{4}-\d+',
    "Entity": r'Emotet|WannaCry|Microsoft'
}

with open("ioc.txt", "w") as f:
    for name, pattern in patterns.items():
        result = re.findall(pattern, text)
        print(name, result)
        f.write(name + ": " + str(result) + "\n")
