import sys, os, subprocess, time, signal
import socket

# 检查端口
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
result = sock.connect_ex(('127.0.0.1', 7860))
sock.close()
if result == 0:
    print("Port 7860 is already in use!")
    sys.exit(1)

os.chdir(os.path.dirname(os.path.abspath(__file__)))
print(f"Starting server from {os.getcwd()}")
sys.stdout.flush()

proc = subprocess.Popen(
    [sys.executable, "main.py", "--mode", "web"],
    stdout=open("server.log", "w", encoding="utf-8"),
    stderr=subprocess.STDOUT,
    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
)

with open("server.pid", "w") as f:
    f.write(str(proc.pid))

print(f"Server started with PID: {proc.pid}")
sys.stdout.flush()
