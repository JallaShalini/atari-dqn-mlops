import requests

url = "http://127.0.0.1:8000/predict"

dummy_state = [[[0 for _ in range(84)] for _ in range(84)] for _ in range(4)]

res = requests.post(url, json={"state": dummy_state})
print(res.status_code)
print(res.json())
