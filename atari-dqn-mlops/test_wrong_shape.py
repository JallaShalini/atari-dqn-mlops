import requests

url = "http://127.0.0.1:8000/predict"

# wrong shape (3,84,84) instead of (4,84,84)
wrong_state = [[[0 for _ in range(84)] for _ in range(84)] for _ in range(3)]

res = requests.post(url, json={"state": wrong_state})

print(res.status_code)
print(res.json())
