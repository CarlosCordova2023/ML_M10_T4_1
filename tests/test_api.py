

import json
import subprocess
import time
import urllib.request

IMAGE = "bc-flask:ci-test"

def docker_build():
    subprocess.run(["docker", "build", "-t", IMAGE, "."], check=True)

def docker_run():
    return subprocess.Popen(
        ["docker", "run", "--rm", "-p", "5000:5000", IMAGE],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )

def wait_healthy(timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://127.0.0.1:5000/ping") as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    raise RuntimeError("API no saludable tras esperar 30s")

def test_endpoints():
    docker_build()
    proc = docker_run()
    try:
        wait_healthy()
        # GET /
        with urllib.request.urlopen("http://127.0.0.1:5000/") as r:
            assert r.status == 200
            info = json.loads(r.read().decode())
            assert "feature_names" in info

        # POST /predict (una instancia con ceros para formato)
        req = urllib.request.Request(
            "http://127.0.0.1:5000/predict",
            data=json.dumps({"features": [0]*30}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r2:
            assert r2.status == 200
            data = json.loads(r2.read().decode())
            assert "predictions" in data

    finally:
        proc.terminate()
# ===========================================================================
