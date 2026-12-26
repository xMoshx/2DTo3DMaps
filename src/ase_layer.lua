-- Writes one hidden layer of an existing .aseprite from a PNG frame sequence; the rest of the
-- file (its visible paint, other layers, frames, tags) is left as it is. The face-map marks
-- (infer_faces.py) are hidden layers like this. Params:
--   file    the .aseprite to edit (saved in place)
--   layer   the layer to write ("group/name" inside a part's group): replaced if it exists, else added on
--           top of the sprite, or of that group; always hidden
--   dir     folder holding f0.png .. f<N-1>.png, all canvas-sized; N must be the sprite's frame count
--   delete  optional: comma-separated layers to remove (e.g. the old names of this one)
--   data    optional: the layer's User Data text (2DTo3DMaps' tokens, e.g. `tile=32` on `plan`)
--
-- Every cel is trimmed to its alpha bounds: an untrimmed full-canvas cel makes Unity's
-- Aseprite importer mis-slice the sprite (Assets/CLAUDE.md). A frame with no pixels gets no cel.
local file  = app.params["file"]
local name  = app.params["layer"]
local dir   = app.params["dir"]
local del   = app.params["delete"] or ""
local data  = app.params["data"]

local spr = app.open(file)
if spr == nil then print("ERR open " .. file); return end

-- n is a layer name, or "group/name" for a layer inside a part's group (read_marks' part layers)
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

local layer = find(name)
if layer == nil then
  local group, leaf = name:match("^([^/]+)/(.+)$")
  local parent = nil
  if group ~= nil then
    for _, l in ipairs(spr.layers) do
      if l.isGroup and l.name == group then parent = l end
    end
    if parent == nil then print("ERR no group " .. group); return end
  end
  layer = spr:newLayer()
  layer.name = leaf or name
  if parent ~= nil then
    layer.parent = parent
    layer.stackIndex = #parent.layers                -- on top inside the group
  end
end
layer.isVisible = false
if data ~= nil and data ~= "" then layer.data = data end

for i, frame in ipairs(spr.frames) do
  local img = Image{ fromFile = dir .. "/f" .. (i - 1) .. ".png" }
  if img == nil then print("ERR frame " .. i); return end
  local old = layer:cel(frame)
  if old then spr:deleteCel(old) end
  local x0, y0, x1, y1 = img.width, img.height, -1, -1
  for it in img:pixels() do
    if app.pixelColor.rgbaA(it()) > 0 then
      if it.x < x0 then x0 = it.x end
      if it.y < y0 then y0 = it.y end
      if it.x > x1 then x1 = it.x end
      if it.y > y1 then y1 = it.y end
    end
  end
  if x1 >= x0 then
    spr:newCel(layer, frame, Image(img, Rectangle(x0, y0, x1 - x0 + 1, y1 - y0 + 1)), Point(x0, y0))
  end
end

for n in string.gmatch(del, "[^,]+") do
  local l = find(n)
  if l ~= nil then spr:deleteLayer(l) end
end

spr:saveAs(file)
print("OK " .. file)
