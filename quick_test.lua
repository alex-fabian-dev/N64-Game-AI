package.path  = package.path  .. ";D:/Alex/random/N64/LuaExt/socket/?.lua;D:/Alex/random/N64/LuaExt/?.lua"
package.cpath = package.cpath .. ";D:/Alex/random/N64/LuaExt/socket/?.dll;D:/Alex/random/N64/LuaExt/?.dll"

local ok, sock = pcall(require, "socket")
if ok then
  print("✅ Loaded LuaSocket:", sock._VERSION or "(unknown)")
else
  print("❌ Failed to require socket:", sock)
end
