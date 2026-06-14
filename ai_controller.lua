local socket = require("socket")

local HOST = "127.0.0.1"
local PORT = 9999

local client = assert(socket.tcp())
client:settimeout(1)
assert(client:connect(HOST, PORT))
print("✅ Connected to Python at " .. HOST .. ":" .. PORT)
client:send("READY\n")

while true do
    emu.frameadvance()

    -- local screen = emu.getscreen()
    local screen = client.getscreen()
    if screen and #screen > 0 then
        local width, height = emu.getscreenwidth(), emu.getscreenheight()
        local bytes_to_send = string.char(table.unpack(screen))  -- convert RGB table to bytes

        -- Send raw frame
        local ok, err = pcall(function()
            client:send("IMG\n" .. #bytes_to_send .. "\n")
            client:send(bytes_to_send)
        end)

        if not ok then
            print("⚠ Failed to send frame:", err)
            break
        end

        local response, recv_err = client:receive("*l")
        if response then
            print("🧠 Prediction:", response)
        else
            print("⚠ Failed to receive prediction:", recv_err)
        end
    else
        print("⚠ Failed to capture frame, skipping")
    end
end

client:close()
print("🔒 Connection closed")
