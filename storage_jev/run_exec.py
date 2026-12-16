import subprocess
import sys
import time

session = sys.argv[1]
timeout_s = sys.argv[2]
script_path = sys.argv[3]
max_tries = 4

for attempt in range(1, max_tries + 1):
    print(f"[run_exec] Attempt {attempt}/{max_tries}: colab exec -s {session} --timeout {timeout_s} -f {script_path}", flush=True)
    cmd = ["colab", "exec", "-s", session, "--timeout", timeout_s, "-f", script_path]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lost = False
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if "RuntimeError: Connection was lost." in line:
                lost = True
                print("\n[run_exec] Detected transient WS handshake drop; terminating hung colab client...", flush=True)
                proc.kill()
                break
        rc = proc.wait(timeout=10)
    except Exception as e:
        proc.kill()
        proc.wait()
        rc = 1
        print(f"[run_exec] Exception: {e}", flush=True)

    if not lost and rc == 0:
        sys.exit(0)
    if not lost and rc != 0:
        print(f"[run_exec] Script exited with non-zero rc={rc} (not a WS drop).", flush=True)
        sys.exit(rc)
    time.sleep(3)

print("[run_exec] Exhausted retries due to WS connection loss.", flush=True)
sys.exit(1)
