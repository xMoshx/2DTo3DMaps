"""A sheet's maps in formats other tools know, for an engine without a shader for ours. 2DTo3DMaps.json's `export` picks them, and each
goes to Exports/ beside the sheet, its frames side by side as in the maps, a part's under its own name (<sheet>.<part>):

    color          <name>_color.png           the paint
    normal         <name>_normal.png          the normal map: x right, y up, z at the viewer (Unity, Godot, OpenGL)
    normal_y_down  <name>_normal_y_down.png   the same with green flipped (Unreal, DirectX)
    depth          <name>_depth_front.png, <name>_depth_back.png    how far behind its ground line each pixel's front and back stand: 16-bit
                   grey, 0 where nothing is; <name>_depth.json says what a step is
    glow           <name>_glow.png            white where the paint glows, black elsewhere; only when something does
    solid          <name>.glb                 what casts its shadow: a closed 3D mesh a frame, wearing the paint. 1 unit is
                   bake.PPU px; the ground line's middle is its origin

Everything here is worked out from the finished maps (Maps~), so it says what they say. A map a sheet has not got (a floor has no
depth, a light no surface) is not exported.
"""
import io
import json
import os
import struct

import numpy as np
from PIL import Image
from scipy import ndimage

import aseprite
import bake
import config
import shader
import sheet_reader

THIN = 1 / bake.PPU     # units: a shell's walls, and the least a solid is deep (paper): one art px


def write(path, last):
    """Writes the exports the settings ask for of one baked sheet, and removes those of the last bake (last: their file names) they no
    longer do, never a file 2DTo3DMaps did not write. -> the file names written."""
    out, names = bake.exports_dir(path), []
    if config.exports():
        os.makedirs(out, exist_ok=True)
        ground = aseprite.ground(path) if path.endswith(".aseprite") else None
        for part in sheet_reader.baked_parts(path):
            for ending, data in unit_exports(sheet_reader.read(path, part), ground).items():
                names.append(os.path.basename(sheet_reader.name_of(path, part)) + ending)
                file = os.path.join(out, names[-1])
                if isinstance(data, np.ndarray):
                    Image.fromarray(data).save(file)
                else:
                    with open(file, "wb") as f:
                        f.write(data)
    for name in set(last) - set(names):
        if os.path.exists(os.path.join(out, name)):
            os.remove(os.path.join(out, name))
    if last and os.path.isdir(out) and not os.listdir(out):
        os.rmdir(out)
    return names


# None is the end of another, so two sheets never write one file ("stone" its glow, "stone_glow" its colour).
ENDINGS = "_color.png", "_normal.png", "_normal_y_down.png", "_depth_front.png", "_depth_back.png", "_depth.json", "_glow.png", ".glb"


def unit_exports(u, ground):
    """One unit's exports (sheet_reader.read's Unit, the sheet's ground row or None) -> {file ending: pixels, or bytes}."""
    wanted, n, out = config.exports(), len(u.frames), {}
    paint = bake.uncrop(np.concatenate(u.frames, axis=1), u.below, (0, 0, 0, 0))
    base = os.path.join(bake.maps_dir(u.path), os.path.basename(sheet_reader.name_of(u.path, u.part)))
    normal, depth, glow = (bake.read_png(base + s + ".png") for s in ("_normal", "_depth", "_emission"))
    h, w = paint.shape[0], paint.shape[1] // n
    ground = h if ground is None else ground
    if "color" in wanted:
        out["_color.png"] = paint
    if normal is not None and "normal" in wanted:
        out["_normal.png"] = normal[..., :3]
    if normal is not None and "normal_y_down" in wanted:
        out["_normal_y_down.png"] = np.dstack([normal[..., 0], 255 - normal[..., 1], normal[..., 2]])
    if depth is not None and "depth" in wanted:
        span, zero = shader.Look.north_max * shader.Look.ppu, shader.Look.north_zero * shader.Look.ppu
        floor = (ground - 0.5 - np.arange(h)[:, None] + zero) / span * 255                 # flat paint lies on the ground: it is as far back as it is drawn up
        for name, c in ("_depth_front.png", 0), ("_depth_back.png", 2):
            north = np.where(depth[..., 3] < 32, floor, depth[..., c])
            out[name] = np.where(paint[..., 3] > 0, np.clip(np.round(north * 257), 1, 65535), 0).astype(np.uint16)
        out["_depth.json"] = json.dumps({"frames": n, "canvas": [w, h], "ground": ground, "span": span, "zero": round(zero, 4),
                                         "read": "north = value / 65535 * span - zero; up = ground - 0.5 - row - north; both px, 0 is nothing there"}).encode()
    if glow is not None and glow[..., 0].any() and "glow" in wanted:
        out["_glow.png"] = glow[..., 0]
    if depth is not None and "solid" in wanted:
        solids = [solid(sp) for sp in shader.sprites(u, ground)]
        if any(len(triangles) for _, triangles in solids):
            out[".glb"] = glb(solids, _skin_colours(paint, n), h - ground, os.path.basename(sheet_reader.name_of(u.path, u.part)))
    return out


# --------------------------------------------------------------------------- the solid ---
# Which way round each side's two triangles go so that they face out (shader.relief_cells: a quad is low, high, low, high).
_OUT, _IN = ((0, 1, 2), (2, 1, 3)), ((0, 2, 1), (2, 3, 1))
_FACING = _IN, _OUT, _OUT, _IN, _IN, _OUT                             # shader.SIDES


def solid(sp):
    """What a sprite's maps cast (shader.relief_cells, and the mesh of their own) as one closed skin -> (points (N, 3) world units,
    triangles (T, 3), every one facing out). The walls between cells that meet are left out. Hollow paint is a shell."""
    (front, back, *_), _ = shader.relief_cells(sp)
    on = sp.casts.ravel()
    shell = on & sp.hollow.ravel()
    along = lambda at, far: np.maximum(at + np.array([0, far, -far]), (-np.inf, -np.inf, 0))    # down the sightline, which crosses every drawn face
    back = np.where((back - front)[..., 1:2] < THIN, along(front, THIN), back)
    boxes = [(front[on & ~shell], back[on & ~shell]), (front[shell], along(front[shell], THIN)), (along(back[shell], -THIN), back[shell])]
    quads, facing = [], []
    for f, b in boxes:                                                 # corners: 0 west low, 1 west high, 2 east low, 3 east high
        for i, side in enumerate((f, b, *(np.stack([f[:, lo], f[:, hi], b[:, lo], b[:, hi]], 1) for lo, hi in ((0, 1), (2, 3), (0, 2), (1, 3))))):
            quads.append(side)
            facing.append(np.full(len(side), i))
    quads, facing = np.concatenate(quads), np.concatenate(facing)
    points, corner = np.unique(np.round(quads.reshape(-1, 3), 5), axis=0, return_inverse=True)
    corner = corner.reshape(-1, 4)
    triangles = _outer(np.take_along_axis(corner[:, None], np.array(_FACING)[facing], 2).reshape(-1, 3))
    if len(sp.shape):
        own, at = np.unique(np.round(sp.shape.reshape(-1, 3), 5), axis=0, return_inverse=True)
        at = at.reshape(-1, 3)
        if volume(own, at) < 0:
            at = at[:, ::-1]
        triangles, points = np.concatenate([triangles, _outer(at) + len(points)]), np.concatenate([points, own])
    used, triangles = np.unique(triangles, return_inverse=True)
    return points[used], triangles.reshape(-1, 3)


def _outer(triangles):
    """The skin of closed cells laid side by side: two triangles on the same corners that face each other are inside, and one with a
    corner folded onto another is no surface. Both go, and what is left is as closed as the cells were."""
    triangles = triangles[(triangles != np.roll(triangles, 1, 1)).all(1)]
    order = np.argsort(triangles, 1)
    way = np.where((order[:, 1] - order[:, 0]) % 3 == 1, 1, -1)                  # an even or an odd turn of its sorted corners
    corners, at = np.unique(np.sort(triangles, 1), axis=0, return_inverse=True)
    left = np.bincount(at.ravel(), way, len(corners)).astype(int)
    corners = np.repeat(corners, np.abs(left), axis=0)
    turned = np.repeat(left < 0, np.abs(left))
    corners[turned] = corners[turned][:, ::-1]
    return corners


def volume(points, triangles):
    """What a closed skin holds, > 0 when it faces out."""
    a, b, c = (points[triangles[:, i]] for i in range(3))
    return float((np.cross(a, b) * c).sum() / 6)


def closed(triangles):
    """Whether a skin has no hole: every edge is run as often one way as the other."""
    edges = np.concatenate([triangles[:, [i, (i + 1) % 3]] for i in range(3)])
    way = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    _, at = np.unique(np.sort(edges, 1), axis=0, return_inverse=True)
    return not np.bincount(at.ravel(), way).any()


def _skin_colours(paint, n):
    """The paint as a solid wears it, RGB: what is not drawn takes its nearest paint's colour, for the solid is rounder than its drawing."""
    out = []
    for f in np.split(paint, n, axis=1):
        there = f[..., 3] > 0
        near = ndimage.distance_transform_edt(~there, return_distances=False, return_indices=True) if there.any() else np.indices(there.shape)
        out.append(f[..., :3][tuple(near)])
    return np.concatenate(out, axis=1)


def glb(solids, texture, below, name):
    """solid()s, one a frame, as a binary glTF 2.0 file: a mesh and a node each, side by side as the frames are, y up and the viewer at +z.
    texture: _skin_colours()'s strip, whose frames are the canvas; below: its rows under the ground line."""
    h, w = texture.shape[0], texture.shape[1] // len(solids)
    ppu, image = shader.LOOK.ppu, io.BytesIO()
    Image.fromarray(texture).save(image, "PNG")
    views, accessors, meshes, nodes, blob = [], [], [], [], bytearray()

    def view(data, **target):
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), **target})
        blob.extend(data + b"\0" * (-len(data) % 4))
        return len(views) - 1

    def accessor(a, kind, component, target, **more):
        accessors.append({"bufferView": view(a.tobytes(), target=target), "componentType": component, "count": a.size if kind == "SCALAR" else len(a),
                          "type": kind, **more})
        return len(accessors) - 1

    for i, (points, triangles) in enumerate(solids):
        if not len(triangles):
            continue
        at = np.stack([points[:, 0], points[:, 2], -points[:, 1]], 1).astype(np.float32)
        drawn = np.stack([i * w + w / 2 + points[:, 0] * ppu, h - below - (points[:, 1] + points[:, 2]) * ppu], 1)    # where the picture shows it
        where = np.clip(drawn, (i * w + 0.01, 0.01), ((i + 1) * w - 0.01, h - 0.01)) / (texture.shape[1], h)
        meshes.append({"name": f"{name} {i + 1}", "primitives": [{"material": 0, "indices": accessor(triangles.astype(np.uint32), "SCALAR", 5125, 34963), "attributes": {
            "POSITION": accessor(at, "VEC3", 5126, 34962, min=at.min(0).tolist(), max=at.max(0).tolist()),
            "TEXCOORD_0": accessor(where.astype(np.float32), "VEC2", 5126, 34962)}}]})
        nodes.append({"name": f"{name} {i + 1}", "mesh": len(meshes) - 1, "translation": [i * w / ppu, 0, 0]})
    said = {"asset": {"version": "2.0", "generator": "2DTo3DMaps"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 1}}],
            "textures": [{"source": 0, "sampler": 0}], "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}],
            "images": [{"bufferView": view(image.getvalue()), "mimeType": "image/png"}],
            "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    text = json.dumps(said, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text \
        + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob)


def demo():
    """A box's solid is that box: closed, facing out, as big as it is. A shell is closed with air inside. The file holds what went in."""
    sp = shader.box_sprite(16, 32, 16)
    points, triangles = solid(sp)
    assert closed(triangles) and abs(volume(points, triangles) - 0.5 * 1 * 0.5) < 0.02, volume(points, triangles)
    assert np.allclose(points.min(0), (0, 0, 0), atol=0.02) and np.allclose(points.max(0), (0.5, 0.5, 1), atol=0.02), (points.min(0), points.max(0))
    assert not closed(triangles[1:])
    sp.hollow[:] = True
    points, shell = solid(sp)
    assert closed(shell) and 0.02 < volume(points, shell) < 0.1, volume(points, shell)
    file = glb([(points, shell)] * 2, np.zeros((48, 32, 3), np.uint8), 0, "box")
    size, = struct.unpack("<I", file[12:16])
    said, blob = json.loads(file[20:20 + size]), file[28 + size:]
    first = said["bufferViews"][said["accessors"][0]["bufferView"]]
    assert len(file) == struct.unpack("<I", file[8:12])[0] and len(said["nodes"]) == 2 and said["buffers"][0]["byteLength"] == len(blob)
    assert (np.frombuffer(blob[first["byteOffset"]:][:first["byteLength"]], np.uint32).reshape(-1, 3) == shell).all()
    assert not any(a != b and a.endswith(b) for a in ENDINGS for b in ENDINGS)


if __name__ == "__main__":
    demo()
