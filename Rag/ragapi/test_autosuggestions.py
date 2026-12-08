import json
import requests

from cloud_answer import generate_cloud_autosuggestions, load_cloud_config

cloud = load_cloud_config()
print("URL:", cloud["url"])
print("MODEL:", cloud["model"])
print("KEY_LOADED:", bool(cloud["api_key"]))

response = requests.post(
    cloud["url"],
    headers={"Authorization": f"Bearer {cloud['api_key']}", "Content-Type": "application/json"},
    json={
        "model": cloud["model"],
        "messages": [
            {"role": "system", "content": 'Return valid JSON only: {"suggestions":["Question one?","Question two?","Question three?"]}'},
            {"role": "user", "content": "Generate three follow-up questions about in-patient hospitalization coverage."},
        ],
        "temperature": 0.1,
        "max_completion_tokens": 180,
        "response_format": {"type": "json_object"},
    },
    timeout=120,
)
print("STATUS:", response.status_code)
print(response.text[:4000])
print("SUGGESTIONS:", generate_cloud_autosuggestions(
    "What is covered for in-patient hospitalization?",
    "In-patient hospitalization expenses are covered when admitted for more than 24 hours.",
    timeout_seconds=120,
))
