-- Renames layers and sets User Data in an existing .aseprite; pixels, frames and tags are left as they are
-- (aseprite.edit_layers checks that). Params:
--   file    the .aseprite to edit (saved in place)
--   rename  optional: "old>new|old>new": a layer or group, "group/name" for a layer inside a part's group
--   data    optional: "name>text|name>text": the layer's or group's User Data; an empty text clears it
local file   = app.params["file"]
local rename = app.params["rename"] or ""
local data   = app.params["data"] or ""

local spr = app.open(file)
if spr == nil then print("ERR open " .. file); return end

-- n is a top-level layer or group, or "group/name" for a layer inside a part's group
local function find(n)
  local group, leaf = n:match("^([^/]+)/(.+)$")
  local list = spr.layers
  if group ~= nil then
    list = nil
    for _, l in ipairs(spr.layers) do
      if l.isGroup and l.name == group then list = l.layers end
    end
    if list == nil then return nil end
    n = leaf
  end
  for _, l in ipairs(list) do
    if l.name == n then return l end
  end
  return nil
end

local function each(spec, fn)
  for item in string.gmatch(spec, "[^|]+") do
    local name, value = item:match("^([^>]+)>(.*)$")
    local l = name and find(name)
    if l == nil then print("ERR no layer " .. tostring(name)); return false end
    fn(l, value)
  end
  return true
end

if not each(rename, function(l, v) l.name = v end) then return end
if not each(data, function(l, v) l.data = v end) then return end
spr:saveAs(file)
print("OK " .. file)
