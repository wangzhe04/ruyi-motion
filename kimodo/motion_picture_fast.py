"""Render the same triangle meshes as the film, in an isolated invisible OpenGL context.

No display or driver is required for the software path. Cells are returned as OpenCV BGR.
All coordinates in the input are world metres, Y up. No motion is inferred in the renderer.
"""
import math
import os
from pathlib import Path
import sys

import numpy as np


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def triangles(sizes, indices):
    """Triangle fan for the convex polygons written by motion_picture._put."""
    if not len(sizes):
        return np.empty((0, 3), np.int32)
    start = np.repeat(np.cumsum(sizes)-sizes, np.maximum(0, sizes-2))
    i = np.arange(len(start))+2*np.repeat(np.arange(len(sizes)), np.maximum(0, sizes-2))+1
    return np.stack((indices[start], indices[i], indices[i+1]), axis=1)


def shade(points, faces, color, smooth, eye, transform=None):
    """One position and colour per triangle corner. Duplicate corners preserve exact contact masks."""
    if transform is not None:
        points = points @ transform[:, :3].T + transform[:, 3]
    xyz = points[faces]
    a, b, c = xyz.transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    if smooth:
        normals = np.array([np.bincount(faces.ravel(), weights=v.repeat(3), minlength=len(points)) for v in normals.T], np.float32).T
    normal = unit(normals)
    front = np.asarray(eye["back"], np.float32)
    key = unit(.55*front + np.asarray([-.44, .95, .26], np.float32))
    light = .59 + .41*np.clip(normal @ key, 0, 1) + .12*np.abs(normal @ front)
    light = light[faces] if smooth else light[:, None]
    rgb = np.asarray(color, np.float32).reshape(-1, 1, 3)*light[:, :, None]
    result = np.empty((*xyz.shape[:2], 6), np.float32)
    result[:, :, :3], result[:, :, 3:] = xyz, np.clip(rgb, 0., 1.)
    return result.reshape(-1, 6)


class Model:
    def __init__(self, arrays, plan):
        self.data, self.plan, self.meshes = arrays, plan, {}

    def mesh(self, name):
        if name not in self.meshes:
            self.meshes[name] = (self.data[name+"_points"], triangles(self.data[name+"_sizes"], self.data[name+"_faces"]))
        return self.meshes[name]

    def layers(self, cell):
        p, data, pose, eye = self.plan, self.data, cell["pose"], cell["eye"]
        solid, translucent = [], []
        def add(geom, color, alpha=1., smooth=False, transform=None):
            if alpha <= 0 or not len(geom[1]):
                return
            chunk = shade(*geom, color, smooth, eye, transform)
            if alpha < 1:
                depth = (np.array(eye["at"])-chunk[:, :3].mean(0)) @ np.array(eye["back"])
                translucent.append((depth, alpha, chunk))
            else:
                solid.append(chunk)
        if cell["floor"]:
            add(self.mesh("floorF"), p["floorColor"])
            add(self.mesh("floorG"), p["gridColor"])
        add((data["body"][pose], data["faces"]), np.array(p["bodyColors"])[data["paint"][pose]], smooth=True)
        for i, alpha in enumerate(cell["mates"]):
            add((data["mate"+str(i)][pose], data["faces"]), p["mateColor"], alpha, True)
        if "loose" in data:
            add((data["loose"][pose], data["looseFaces"]), np.array(p["looseColors"])[data["looseTones"]], smooth=True)
        cut = dict(cell["cuts"])
        for k, (item, alpha) in enumerate(zip(p["solids"], cell["alpha"])):
            if alpha <= 0:
                continue
            place = data["places"][pose, k].astype(np.float32)
            name = "cut"+cut[k] if k in cut else "solid"+str(k)
            lines = "line"+cut[k] if k in cut else ("near" if cell["near"] else "wide")+str(k)
            add(self.mesh(name), item["color"], alpha, item["smooth"], place)
            add(self.mesh(lines), item["edge"], min(1., alpha+.35), False, place)
        for key in cell["extras"]:
            item = p["extras"][key]
            add(self.mesh("extra"+key), item["color"], item["alpha"])
        yield 1., np.concatenate(solid)
        for _, alpha, vertices in sorted(translucent, key=lambda v:-v[0]):
            yield alpha, vertices


def camera(eye, width, height):
    """Row-major transform, homogeneous world to clip. Pixel centres agree with motion_picture.project."""
    m = np.eye(4)
    m[:3, :3] = np.array([eye["right"], eye["up"], -np.array(eye["back"])])
    m[:3, 3] = -m[:3, :3] @ eye["at"]
    a, b = eye["near"], eye["far"]
    if "span" in eye:
        m[0] *= 2/eye["span"]
        m[2] = (2*m[2]-(b+a)*m[3])/(b-a)
    else:
        m[0] /= math.tan(math.radians(eye["angle"])/2)
        m[3] = m[2]
        m[2] = m[2]*(b+a)/(b-a)
        m[2, 3] -= 2*a*b/(b-a)
    m[1] *= np.linalg.norm(m[0, :3])*width/height
    return m


VERTEX = """#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 color;
uniform mat4 project;
out vec3 rgb;
void main(){gl_Position = project * vec4(position,1.0); rgb=color;}
"""
PIXEL = """#version 330 core
in vec3 rgb;
uniform float opacity;
out vec4 pixel;
void main(){pixel=vec4(rgb,opacity);}
"""


def hardware(model, report):
    """Only called in a short lived child process, never from a GUI or a shared graphics context."""
    import ctypes
    import cv2
    import glfw
    if not glfw.init():
        raise RuntimeError("No graphics context")
    window = None
    try:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.DOUBLEBUFFER, glfw.FALSE)
        window = glfw.create_window(64, 64, "Ruyi Motion", None, None)
        if not window:
            raise RuntimeError("OpenGL 3.3 unavailable")
        glfw.make_context_current(window)
        from OpenGL import GL as gl
        from OpenGL.GL import shaders
        report["renderer"] = gl.glGetString(gl.GL_RENDERER).decode("utf8", "replace")
        program = shaders.compileProgram(shaders.compileShader(VERTEX, gl.GL_VERTEX_SHADER),
                                         shaders.compileShader(PIXEL, gl.GL_FRAGMENT_SHADER))
        gl.glUseProgram(program)
        matrix, opacity = [gl.glGetUniformLocation(program, key) for key in ("project", "opacity")]
        gl.glBindVertexArray(gl.glGenVertexArrays(1))
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, gl.glGenBuffers(1))
        for k in (0, 1):
            gl.glEnableVertexAttribArray(k)
            gl.glVertexAttribPointer(k, 3, gl.GL_FLOAT, False, 24, ctypes.c_void_p(12*k))
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        gl.glClearColor(*model.plan["background"], 1.)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, gl.glGenFramebuffers(1))
        buffers = gl.glGenRenderbuffers(2)
        scale = 2
        sizes = np.max([c["size"] for c in model.plan["cells"]], axis=0)*scale
        for buffer, fmt, attachment in zip(buffers, (gl.GL_RGBA8, gl.GL_DEPTH_COMPONENT24), (gl.GL_COLOR_ATTACHMENT0, gl.GL_DEPTH_ATTACHMENT)):
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, buffer)
            gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, fmt, int(sizes[0]), int(sizes[1]))
            gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, attachment, gl.GL_RENDERBUFFER, buffer)
        if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Offscreen framebuffer unavailable")
        for cell in model.plan["cells"]:
            w, h = cell["size"]
            gl.glViewport(0, 0, w*scale, h*scale)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            gl.glUniformMatrix4fv(matrix, 1, True, camera(cell["eye"], w, h).astype(np.float32))
            for alpha, vertices in model.layers(cell):
                gl.glBufferData(gl.GL_ARRAY_BUFFER, vertices.nbytes, vertices, gl.GL_STREAM_DRAW)
                gl.glUniform1f(opacity, alpha)
                if alpha < 1.:
                    # Only the nearest surface of a transparent object contributes.
                    gl.glColorMask(False, False, False, False)
                    gl.glDrawArrays(gl.GL_TRIANGLES, 0, len(vertices))
                    gl.glColorMask(True, True, True, True)
                    gl.glDepthFunc(gl.GL_EQUAL)
                    gl.glEnable(gl.GL_BLEND)
                gl.glDrawArrays(gl.GL_TRIANGLES, 0, len(vertices))
                gl.glDisable(gl.GL_BLEND)
                gl.glDepthFunc(gl.GL_LESS)
            raw = gl.glReadPixels(0, 0, w*scale, h*scale, gl.GL_BGR, gl.GL_UNSIGNED_BYTE)
            image = np.frombuffer(raw, np.uint8).reshape(h*scale, w*scale, 3)[::-1]
            yield cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    finally:
        if window:
            glfw.destroy_window(window)
        glfw.terminate()


def _clip(v, plane):
    """Clip just the triangles straddling the near or far plane before perspective division."""
    d = v[:, :, 3]+plane*v[:, :, 2]
    inside = d >= 0
    ok = inside.all(1)
    extra = []
    for tri, dots in zip(v[~ok & inside.any(1)], d[~ok & inside.any(1)]):
        points = []
        for j in range(3):
            if (dots[j-1] >= 0) != (dots[j] >= 0):
                weight = dots[j-1]/(dots[j-1]-dots[j])
                points.append(tri[j-1]+weight*(tri[j]-tri[j-1]))
            if dots[j] >= 0:
                points.append(tri[j])
        extra.extend([points[0], points[i-1], points[i]] for i in range(2, len(points)))
    return np.concatenate((v[ok], np.asarray(extra))) if extra else v[ok]


def raster(vertices, m, w, h, zbuf, rgb, alpha):
    """Barycentric z-buffer. Iterate bounding boxes in bounded batches, including for extreme closeups."""
    projected = vertices[:, :3] @ m[:, :3].T+m[:, 3]
    mesh = np.column_stack((projected, vertices[:, 3:])).reshape(-1, 3, 7)
    v = _clip(_clip(mesh, 1), -1)
    if not v.size:
        return
    v[:, :, :3] /= v[:, :, 3:4]
    v[:, :, :2] = v[:, :, :2]*[w*.5, -h*.5]+[w*.5-.5, h*.5-.5]
    lo = np.ceil(np.clip(v[:, :, :2].min(1), [0, 0], [w, h])).astype(int)
    hi = np.floor(np.clip(v[:, :, :2].max(1), [-1, -1], [w-1, h-1])).astype(int)
    sx, sy = np.maximum(0, hi-lo+1).T
    totals = np.cumsum(sx*sy)
    pending = np.empty_like(rgb) if alpha < 1 else rgb
    prior = zbuf.copy() if alpha < 1 else None
    first, offset = 0, 0
    while first < len(v):
        end = max(first+1, int(totals.searchsorted(offset+280000, side="right")))
        ids = np.repeat(np.arange(first, end), sx[first:end]*sy[first:end])
        loc = np.arange(offset, totals[end-1])-(totals[ids]-sx[ids]*sy[ids])
        first, offset = end, totals[end-1]
        px, py = lo[ids, 0]+loc%sx[ids], lo[ids, 1]+loc//sx[ids]
        a, b, c = v[ids, :, :2].transpose(1, 2, 0)
        dx, dy = px-a[0], py-a[1]
        x1, y1 = b-a
        x2, y2 = c-a
        area = x1*y2-x2*y1
        valid = np.abs(area) > 1.e-8
        area[~valid] = 1.
        u, t = (dx*y2-dy*x2)/area, (dy*x1-dx*y1)/area
        valid &= (u >= -1.e-7) & (t >= -1.e-7) & (u+t <= 1.+1.e-7)
        i, pos = ids[valid], (px+w*py)[valid]
        weight = np.column_stack(((1.-u-t)[valid], u[valid], t[valid]))
        depth = (weight*v[i, :, 2]).sum(1)
        near = depth < zbuf[pos]
        np.minimum.at(zbuf, pos, depth)
        seen = near & (depth == zbuf[pos])
        verts = v[i[seen]]
        k = weight[seen]/verts[:, :, 3]
        pending[pos[seen]] = (k[:, :, None]*verts[:, :, 4:]).sum(1)/k.sum(1, keepdims=True)
    if alpha < 1.:
        touched = prior > zbuf
        rgb[touched] += alpha*(pending[touched]-rgb[touched])


def software(model):
    for cell in model.plan["cells"]:
        w, h = cell["size"]
        rgb = np.tile(model.plan["background"], (w*h, 1))
        zbuf = np.full(w*h, 1.)
        matrix = camera(cell["eye"], w, h)
        for alpha, vertices in model.layers(cell):
            raster(vertices, matrix, w, h, zbuf, rgb, alpha)
        yield np.ascontiguousarray(np.rint(255*rgb.reshape(h, w, 3)[:, :, ::-1]).astype(np.uint8))


def child(folder):
    import json
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x8003)
    with np.load(folder / "picture.npz", allow_pickle=False) as saved:
        data = dict(saved)
    plan = json.loads((folder / "picture.json").read_text(encoding="utf8"))
    report = {}
    for i, image in enumerate(hardware(Model(data, plan), report)):
        np.save(folder/f"fast-{i}.npy", image, allow_pickle=False)
    (folder/"renderer.json").write_text(json.dumps(report), encoding="utf8")


def render(folder, arrays, plan, info, *, stream=False):
    """Graphics library faults stay in a child. A missing or unsuccessful driver never discards a take."""
    import json
    import subprocess
    folder = Path(folder)
    def images():
        for i, cell in enumerate(plan["cells"]):
            item = folder/f"fast-{i}.npy"
            im = np.load(item, allow_pickle=False)
            if im.dtype != np.uint8 or im.shape != (cell["size"][1], cell["size"][0], 3):
                raise ValueError("Unexpected dimensions in offscreen frame.")
            if stream:
                item.unlink()
            yield im

    cause = None
    if not info.get("software") and os.getenv("RUYI_MOTION_SOFTWARE") != "1":
        try:
            p = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(folder.resolve())],
                               cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=240 if stream else 45, check=False)
            if not p.returncode:
                if all((folder/f"fast-{i}.npy").is_file() for i in range(len(plan["cells"]))):
                    info["renderer"] = json.loads((folder/"renderer.json").read_text(encoding="utf8"))["renderer"]
                    return images() if stream else list(images())
            cause = "Offscreen graphics worker did not deliver all views."
        except (subprocess.TimeoutExpired, OSError, LookupError, ValueError, EOFError):
            cause = "Offscreen graphics worker unavailable."
    info.update(renderer="software")
    if cause:
        info.update(fallback=cause)
    result = software(Model(arrays, plan))
    return result if stream else list(result)


if __name__ == "__main__":
    child(Path(sys.argv[1]))
