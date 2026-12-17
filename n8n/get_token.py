"""Prints the API token that n8n needs.   python n8n/get_token.py [http://127.0.0.1:8000]

n8n sends it as `Authorization: Bearer <token>`, so every document n8n reads is saved in the history of that account
and goes to the Review queue when a check fails or the confidence is low (an anonymous call is read but not saved).
"""
import getpass
import sys

import requests

api = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
r = requests.post(f"{api}/auth/login", json={"email": input("Email: "), "password": getpass.getpass()}, timeout=30)
r.raise_for_status()
print("\nIn n8n: Credentials > Header Auth   Name: Authorization   Value:")
print(f"Bearer {r.json()['token']}")
