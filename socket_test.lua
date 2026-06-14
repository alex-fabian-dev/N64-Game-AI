local socket = require("socket.core")  -- explicitly load core module
local tcp = assert(socket.tcp())

local host = "127.0.0.1"
local port = 9999

assert(tcp:connect(host, port))
tcp:settimeout(0) -- non-blocking mode

print(string.format("✅ Connected to Python at %s:%d", host, port))

while true do
    -- Send message every few frames
    tcp:send("Hello from BizHawk!\n")

    local response, err = tcp:receive("*l")
    if response then
        print("📩 Received from Python:", response)
    end

    emu.frameadvance()
end
