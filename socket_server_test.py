import socket

HOST = "127.0.0.1"
PORT = 9999

print(f"🚀 Starting Python socket server on {HOST}:{PORT}")
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((HOST, PORT))
server.listen(1)

conn, addr = server.accept()
print(f"✅ Connected by {addr}")

try:
    while True:
        data = conn.recv(1024)
        if not data:
            break
        print("📨 Received from BizHawk:", data.decode().strip())
        conn.sendall(b"Hello from Python!\n")
except KeyboardInterrupt:
    print("🛑 Stopped by user.")
finally:
    conn.close()
    server.close()
