import urllib.request
import json

URL = "http://127.0.0.1:8000/api/chat"
QUERY = "Boiler 4 pressure relief valve"

for role in ["employee", "ehs_staff", "ehs_manager"]:
    payload = json.dumps({"query": QUERY, "role": role}).encode("utf-8")
    req = urllib.request.Request(
        URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        print(f"\n=== ROLE: {role} (abstained={data['abstained']}, audit_id={data['audit_log_id']}) ===")
        print("Answer:", data["answer"])
        print("Citations:", [(c["tag"], c["classification"], c["title"]) for c in data["citations"]])