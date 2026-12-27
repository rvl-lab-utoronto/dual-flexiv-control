"""Pictures of the simulated table that look like the rig's.

The simulator's ray tracer says what every pixel hits and how that surface faces. The colours come
from photographs (``dual_flexiv_control.real2sim.look`` makes the file): the blocks wear the real
ones' faces, and the table and the room behind it are the empty rig as its static camera sees it,
with the simulated things' shadows on the table. Only the colour pictures change; depth is the ray
tracer's. Only on a GPU (a picture takes .03 s there and 17 on a core).

The light is an even patch of ceiling, longer along the table than across and leaning in from
behind it, as the recordings show it: of 274 block faces in 18 start pictures (linear colour), one
looking up has .8, one along the table's length .25, one towards the camera .04, and shadows are
dark and soft in front of what stands on the table and hardly there under a raised arm. Each pixel
asks ``STRIP`` points of the patch and ``DOME`` directions of the room whether a block or a link of a
hand is in the way, its neighbours ask others, and the answers are then shared between them.
"""

from __future__ import annotations

import numpy as np
import warp as wp

# The patch of light, as angles from straight up: its middle and half its reach, along the table and across.
LIGHT = {"along_deg": 0., "along_reach_deg": 45., "across_deg": 36., "across_reach_deg": 8.,
         "ambient": .06,        # what the room throws back, of what a face looking up gets from the patch
         "things": .75,         # the arms' and hands' own colours under that light
         "soften_px": .65}      # the camera's own blur
STRIP, DOME = 16, 8
STRIP_N, DOME_N = wp.constant(STRIP), wp.constant(DOME)
CASTING = ("link6", "link7", "flange", "hand", "finger", "tip", "reach", "bar", "knuckle")     # what of an arm comes near enough to darken the table


@wp.func
def _linear(c: wp.vec3f) -> wp.vec3f:
    return wp.vec3f(wp.pow(c[0], 2.2), wp.pow(c[1], 2.2), wp.pow(c[2], 2.2))


@wp.func
def _display(c: wp.vec3f) -> wp.vec3f:
    return wp.vec3f(wp.pow(wp.clamp(c[0], 0., 1.), 1. / 2.2), wp.pow(wp.clamp(c[1], 0., 1.), 1. / 2.2),
                    wp.pow(wp.clamp(c[2], 0., 1.), 1. / 2.2))


@wp.func
def _sample(picture: wp.array2d(dtype=wp.vec3f), u: float, v: float) -> wp.vec3f:
    """A picture at a pixel position, between its four nearest pixels."""
    h, w = picture.shape[0], picture.shape[1]
    x, y = wp.clamp(u - .5, 0., float(w) - 1.001), wp.clamp(v - .5, 0., float(h) - 1.001)
    i, j = int(x), int(y)
    a, b = x - float(i), y - float(j)
    return ((1. - b) * ((1. - a) * picture[j, i] + a * picture[j, i + 1])
            + b * ((1. - a) * picture[j + 1, i] + a * picture[j + 1, i + 1]))


@wp.func
def _blocked(at: wp.vec3f, way: wp.vec3f, boxes: wp.array(dtype=wp.transformf), halves: wp.array(dtype=wp.vec3f),
             own: int) -> bool:
    """Whether a ray meets any of the boxes but its own: a block has no hollow to throw a shadow into."""
    for i in range(boxes.shape[0]):
        if i == own:
            continue
        o = wp.transform_point(boxes[i], at)
        d = wp.quat_rotate(wp.transform_get_rotation(boxes[i]), way)
        h = halves[i]
        near, far = float(0.), float(10.)
        for k in range(3):
            if wp.abs(d[k]) < 1e-6:
                if wp.abs(o[k]) > h[k]:
                    far = -1.
            else:
                a, b = (-h[k] - o[k]) / d[k], (h[k] - o[k]) / d[k]
                near = wp.max(near, wp.min(a, b))
                far = wp.min(far, wp.max(a, b))
        if near < far:
            return True
    return False


@wp.func
def _radical(i: int, base: int) -> float:
    out, f = float(0.), 1. / float(base)
    while i > 0:
        out += f * float(i % base)
        i = i // base
        f /= float(base)
    return out


@wp.kernel
def _surface(depth: wp.array4d(dtype=wp.float32), shape: wp.array4d(dtype=wp.uint32), normal: wp.array4d(dtype=wp.vec3f),
             camera: int, pose: wp.mat44f, lens: wp.vec4f, kind: wp.array(dtype=wp.int32), body: wp.array(dtype=wp.int32),
             bodies: wp.array(dtype=wp.transformf), boxes: wp.array(dtype=wp.transformf), halves: wp.array(dtype=wp.vec3f),
             patch: wp.vec4f, ambient: float, full: float, light: wp.array2d(dtype=wp.float32), faces: wp.array2d(dtype=wp.vec4f)):
    """How much light arrives at each pixel's surface, 1 being all a face looking up can get."""
    y, x = wp.tid()
    z = depth[0, camera, y, x]
    hit = shape[0, camera, y, x]
    light[y, x] = 1.
    faces[y, x] = wp.vec4f(0., 0., 0., -9.)
    if not (z > 0.) or hit >= wp.uint32(kind.shape[0]):
        return
    s = int(hit)
    n = wp.normalize(normal[0, camera, y, x])
    if kind[s] >= 0:            # a block's eased edge is lit as the face it borders
        turn = wp.transform_get_rotation(bodies[body[s]])
        m = wp.quat_rotate_inv(turn, n)
        a = wp.vec3f(wp.abs(m[0]), wp.abs(m[1]), wp.abs(m[2]))
        flat = wp.vec3f(0., 0., wp.sign(m[2]))
        if a[0] > a[1] and a[0] > a[2]:
            flat = wp.vec3f(wp.sign(m[0]), 0., 0.)
        elif a[1] > a[2]:
            flat = wp.vec3f(0., wp.sign(m[1]), 0.)
        n = wp.normalize(wp.quat_rotate(turn, flat * .8 + m * .2))
    at = wp.transform_point(pose, wp.vec3f((float(x) + .5 - lens[2]) / lens[0] * z, (float(y) + .5 - lens[3]) / lens[1] * z, z))
    at = at + n * 6e-4
    faces[y, x] = wp.vec4f(n[0], n[1], n[2], float(kind[s]))
    # Sixteen neighbours, sixteen different sets of rays.
    spot = (x % 4) + 4 * (y % 4)
    direct = float(0.)
    for i in range(STRIP_N):
        index = i * 16 + (spot * 7) % 16 + 1
        ax = patch[0] + patch[1] * (2. * _radical(index, 2) - 1.)
        ay = patch[2] + patch[3] * (2. * _radical(index, 3) - 1.)
        way = wp.normalize(wp.vec3f(wp.tan(ax), wp.tan(ay), 1.))
        lit = wp.dot(n, way)
        if lit > 0. and not _blocked(at, way, boxes, halves, kind[s]):
            direct += lit
    around = float(0.)
    side = wp.vec3f(1., 0., 0.)
    if wp.abs(n[0]) > .7:
        side = wp.vec3f(0., 1., 0.)
    t1 = wp.normalize(wp.cross(n, side))
    t2 = wp.cross(n, t1)
    for i in range(DOME_N):
        index = i * 16 + (spot * 5) % 16 + 1
        r = wp.sqrt(_radical(index, 2))
        phi = 6.2831853 * _radical(index, 3)
        way = t1 * (r * wp.cos(phi)) + t2 * (r * wp.sin(phi)) + n * wp.sqrt(wp.max(0., 1. - r * r))
        if way[2] < 0.:
            around += .25        # the table, itself lit
        elif not _blocked(at, way, boxes, halves, kind[s]):
            around += 1.
    light[y, x] = direct / full + ambient * around / float(DOME_N)


@wp.kernel
def _share(light: wp.array2d(dtype=wp.float32), faces: wp.array2d(dtype=wp.vec4f), shift: int, out: wp.array2d(dtype=wp.float32)):
    """Each pixel's light, evened out with its neighbours' on the same surface."""
    y, x = wp.tid()
    mine = faces[y, x]
    total, weight = float(0.), float(0.)
    for j in range(4):          # four by four: one of each set of rays
        for i in range(4):
            v, u = y + (j - 1 - shift), x + (i - 1 - shift)
            if v < 0 or u < 0 or v >= light.shape[0] or u >= light.shape[1]:
                continue
            other = faces[v, u]
            if other[3] != mine[3] or mine[0] * other[0] + mine[1] * other[1] + mine[2] * other[2] < .95:
                continue
            total += light[v, u]
            weight += 1.
    out[y, x] = total / wp.max(weight, 1.)


@wp.kernel
def _shade(light: wp.array2d(dtype=wp.float32), depth: wp.array4d(dtype=wp.float32), shape: wp.array4d(dtype=wp.uint32),
           normal: wp.array4d(dtype=wp.vec3f), camera: int, pose: wp.mat44f, lens: wp.vec4f, fixed: int,
           colour: wp.array(dtype=wp.vec3f), kind: wp.array(dtype=wp.int32), body: wp.array(dtype=wp.int32),
           bodies: wp.array(dtype=wp.transformf), things: float, open_table: float, half: wp.vec3f,
           top: wp.array3d(dtype=wp.vec3f), side: wp.array3d(dtype=wp.vec3f), end: wp.array3d(dtype=wp.vec3f),
           plate: wp.array2d(dtype=wp.vec3f), table: wp.array2d(dtype=wp.float32), into: wp.mat44f, plate_lens: wp.vec4f,
           bare: wp.vec3f, room: wp.vec3f, edge: float, out: wp.array2d(dtype=wp.vec3f)):
    y, x = wp.tid()
    z = depth[0, camera, y, x]
    hit = shape[0, camera, y, x]
    if not (z > 0.) or hit >= wp.uint32(kind.shape[0]):
        # Past everything the simulator has. Only the fixed camera's own picture knows what is there.
        out[y, x] = room
        if fixed == 1:
            out[y, x] = _sample(plate, float(x) + .5, float(y) + .5)
        return
    s = int(hit)
    n = wp.normalize(normal[0, camera, y, x])
    at = wp.transform_point(pose, wp.vec3f((float(x) + .5 - lens[2]) / lens[0] * z, (float(y) + .5 - lens[3]) / lens[1] * z, z))
    arrives = light[y, x]
    if kind[s] >= 0:            # a block
        pose_b = bodies[body[s]]
        p = wp.transform_point(wp.transform_inverse(pose_b), at)
        m = wp.quat_rotate_inv(wp.transform_get_rotation(pose_b), n)
        a = wp.vec3f(wp.abs(m[0]), wp.abs(m[1]), wp.abs(m[2]))
        # A straightened face's columns run so that its writing reads right from outside.
        u, v, w = p[0] / half[0] * .5 + .5, p[1] / half[1] * .5 + .5, p[2] / half[2] * .5 + .5
        c = wp.vec3f(0.)
        if a[2] >= a[0] and a[2] >= a[1]:
            if m[2] > 0.:
                u = 1. - u
            # A block's two broad faces are not the same one.
            face = (kind[s] + 5 * int(m[2] < 0.)) % top.shape[0]
            c = _sample(top[face], u * float(top.shape[2]), v * float(top.shape[1]))
        elif a[1] >= a[0]:
            if m[1] < 0.:
                u = 1. - u
            face = (2 * kind[s] + int(m[1] > 0.)) % side.shape[0]
            c = _sample(side[face], u * float(side.shape[2]), w * float(side.shape[1]))
        else:
            if m[0] > 0.:
                v = 1. - v
            face = (2 * kind[s] + int(m[0] > 0.)) % end.shape[0]
            c = _sample(end[face], v * float(end.shape[2]), w * float(end.shape[1]))
        out[y, x] = c * arrives
    elif kind[s] == -1:         # the table
        q = wp.transform_point(into, at)
        px, py = plate_lens[0] * q[0] / q[2] + plate_lens[2], plate_lens[1] * q[1] / q[2] + plate_lens[3]
        if q[2] > .05:
            # Past the photograph's sides the table goes on as it was there; a wrist camera sees no room on it.
            px = wp.clamp(px, 3., float(plate.shape[1]) - 3.)
            py = wp.clamp(py, 0., float(plate.shape[0]) - 3.)
            if fixed == 0:
                py = wp.max(py, edge)
            c = _sample(plate, px, py)
            if table[int(py), int(px)] > 0.:
                c = c * wp.min(1., arrives / open_table)
            out[y, x] = c
        else:
            out[y, x] = bare * wp.min(1., arrives / open_table)
    else:
        out[y, x] = _linear(colour[s]) * arrives * things


@wp.kernel
def _soften(picture: wp.array2d(dtype=wp.vec3f), across: int, weights: wp.vec3f, out: wp.array2d(dtype=wp.vec3f)):
    y, x = wp.tid()
    total = wp.vec3f(0.)
    for k in range(-2, 3):
        i, j = x, y
        if across == 1:
            i = wp.clamp(x + k, 0, picture.shape[1] - 1)
        else:
            j = wp.clamp(y + k, 0, picture.shape[0] - 1)
        total += weights[wp.abs(k)] * picture[j, i]
    out[y, x] = total


@wp.kernel
def _bytes(picture: wp.array2d(dtype=wp.vec3f), out: wp.array3d(dtype=wp.uint8)):
    y, x = wp.tid()
    c = _display(picture[y, x])
    for k in range(3):
        out[y, x, k] = wp.uint8(c[k] * 255. + .5)


class Look:
    """Draws one world's cameras with the photographs of ``path``."""

    def __init__(self, path, model, block_bodies, block_size, table_top: float, light: dict | None = None) -> None:
        with np.load(path) as kept:
            photos = {name: kept[name] for name in kept.files}
        self.model, self.device = model, model.device

        def linear(picture):
            return np.power(np.asarray(picture, dtype=np.float32) / 255., 2.2)

        self.faces = [wp.array(photos[name].astype(np.float32), dtype=wp.vec3f, device=self.device)
                      for name in ("top", "side", "end")]
        plate, table = linear(photos["plate"]), photos["table"].astype(np.float32)
        self.plate = wp.array(plate, dtype=wp.vec3f, device=self.device)
        self.table = wp.array(table, dtype=wp.float32, device=self.device)
        self.bare = wp.vec3f(*[float(v) for v in np.median(plate[table > 0], axis=0)])
        self.room = wp.vec3f(*[float(v) for v in np.median(plate[table == 0], axis=0)])
        self.edge = float(np.argmax(table > 0, axis=0).max()) + 4.      # the first row that is table all along
        camera = np.array(photos["camera"], dtype=float)
        camera[2, 3] += table_top
        self.into = wp.mat44f(np.linalg.inv(camera).astype(np.float32))
        K = photos["K"]
        self.plate_lens = wp.vec4f(float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        of_body = model.shape_body.numpy()
        block = {int(b): i for i, b in enumerate(block_bodies)}
        # A block's number, -1 for what stands on the world itself (the table), -2 for the arms and hands.
        kind = np.array([block.get(int(b), -1 if b < 0 else -2) for b in of_body], dtype=np.int32)
        self.kind = wp.array(kind, dtype=wp.int32, device=self.device)
        self.half = wp.vec3f(*[float(v) / 2 for v in block_size])
        light = {**LIGHT, **(light or {})}
        angles = np.radians([light[name] for name in ("along_deg", "along_reach_deg", "across_deg", "across_reach_deg")])
        self.patch, self.ambient, self.things = wp.vec4f(*angles.tolist()), float(light["ambient"]), float(light["things"])
        # What an unshadowed face looking up gets: the same for the patch's points everywhere.
        ax, ay = (np.linspace(-1, 1, 201)[:, None] * angles[1] + angles[0], np.linspace(-1, 1, 201)[None] * angles[3] + angles[2])
        self.full = float(STRIP * np.mean(1. / np.sqrt(1. + np.tan(ax) ** 2 + np.tan(ay) ** 2)))
        self._casters(model, kind, block_size)
        near = np.exp(-.5 * (np.arange(3) / light["soften_px"]) ** 2)
        near /= near[0] + 2 * near[1:].sum()
        self.weights = wp.vec3f(*[float(v) for v in near])
        self._ready = {}

    def _casters(self, model, kind, block_size) -> None:
        """What throws shadows, as boxes: the blocks (the n-th box is block n's), and each part of a hand or wrist."""
        import newton

        names = [str(label).rsplit("/", 1)[-1] for label in model.body_label]
        body, where = model.shape_body.numpy(), model.shape_transform.numpy()
        scale, types = model.shape_scale.numpy(), model.shape_type.numpy()
        self._of, self._at, halves = [], [], []
        for number in range(int(kind.max()) + 1):
            self._of.append(int(body[int(np.flatnonzero(kind == number)[0])]))
            self._at.append(wp.transform_identity())
            halves.append([float(v) / 2 - 2e-4 for v in block_size])
        reach = {}
        for index in np.flatnonzero(kind == -2):
            of = int(body[index])
            if not any(part in names[of] for part in CASTING):
                continue
            source = model.shape_source[index]
            if hasattr(source, "vertices"):
                points = np.asarray(source.vertices, dtype=float) * scale[index]
            elif int(types[index]) == int(newton.GeoType.BOX):
                points = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * scale[index]
            else:
                continue        # what it stands for has a mesh too
            x, y, z, *turn = (float(v) for v in where[index])
            points = points @ np.array(wp.quat_to_matrix(wp.quat(*turn))).reshape(3, 3).T + (x, y, z)
            low, high = reach.get(of, (np.inf, -np.inf))
            reach[of] = (np.minimum(low, points.min(axis=0)), np.maximum(high, points.max(axis=0)))
        for of, (low, high) in reach.items():
            self._of.append(of)
            self._at.append(wp.transform(*[float(v) for v in (low + high) / 2], 0., 0., 0., 1.))
            halves.append(((high - low) / 2 * .9).tolist())     # a part does not fill the corners of its box
        self.halves = wp.array(np.array(halves, dtype=np.float32), dtype=wp.vec3f, device=self.device)
        self.boxes = wp.zeros(len(halves), dtype=wp.transformf, device=self.device)

    def _place(self, state) -> None:
        body_q = state.body_q.numpy()
        self.boxes.assign(np.array([np.array(wp.transform_inverse(wp.transform_multiply(
            wp.transform(*[float(v) for v in body_q[of]]), at))) for of, at in zip(self._of, self._at)], dtype=np.float32))

    def render(self, renderer, state) -> dict:
        """``{camera name: {"rgb", "depth"}}``, as the renderer itself would answer."""
        sensor, model = renderer.sensor, self.model
        if id(renderer) not in self._ready:
            images = []
            for one in renderer._passes:
                size = (1, len(one["members"]), one["height"], one["width"])
                flat = (one["height"], one["width"])
                images.append({
                    "light": wp.zeros(flat, dtype=wp.float32, device=self.device), "even": wp.zeros(flat, dtype=wp.float32, device=self.device),
                    "faces": wp.zeros(flat, dtype=wp.vec4f, device=self.device), "depth": wp.zeros(size, dtype=wp.float32, device=self.device),
                    "shape": wp.zeros(size, dtype=wp.uint32, device=self.device), "normal": wp.zeros(size, dtype=wp.vec3f, device=self.device),
                    "a": wp.zeros(flat, dtype=wp.vec3f, device=self.device), "b": wp.zeros(flat, dtype=wp.vec3f, device=self.device),
                    "bytes": wp.zeros((*flat, 3), dtype=wp.uint8, device=self.device)})
            self._ready[id(renderer)] = images
        body_q = state.body_q.numpy() if any(camera.parent_body >= 0 for camera in renderer.cameras) else None
        model.bvh_refit_shapes(state)
        self._place(state)
        out = {}
        for one, image in zip(renderer._passes, self._ready[id(renderer)]):
            renderer._write_transforms(one, body_q)
            sensor.update(state, camera_transforms=one["transforms"], camera_rays=one["rays"],
                          forward_depth_image=image["depth"], shape_index_image=image["shape"], normal_image=image["normal"])
            depth = np.nan_to_num(image["depth"].numpy()[0], nan=0., posinf=0., neginf=0.)
            for slot, index in enumerate(one["members"]):
                camera = renderer.cameras[index]
                pose = np.asarray(camera.pose_on_body(body_q, body_offset=0), dtype=np.float32)
                size, lens = (one["height"], one["width"]), wp.vec4f(float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy))
                seen = [image["depth"], image["shape"], image["normal"], slot, wp.mat44f(pose), lens]
                wp.launch(_surface, dim=size, device=self.device, inputs=[
                    *seen, self.kind, model.shape_body, state.body_q, self.boxes, self.halves, self.patch, self.ambient, self.full],
                    outputs=[image["light"], image["faces"]])
                for shift, a, b in ((0, "light", "even"), (1, "even", "light")):
                    wp.launch(_share, dim=size, device=self.device, inputs=[image[a], image["faces"], shift], outputs=[image[b]])
                wp.launch(_shade, dim=size, device=self.device, inputs=[
                    image["light"], *seen, int(camera.parent_body < 0), model.shape_color, self.kind, model.shape_body,
                    state.body_q, self.things, 1. + self.ambient, self.half,
                    *self.faces, self.plate, self.table, self.into, self.plate_lens, self.bare, self.room, self.edge], outputs=[image["a"]])
                wp.launch(_soften, dim=image["a"].shape, device=self.device, inputs=[image["a"], 1, self.weights], outputs=[image["b"]])
                wp.launch(_soften, dim=image["a"].shape, device=self.device, inputs=[image["b"], 0, self.weights], outputs=[image["a"]])
                wp.launch(_bytes, dim=image["a"].shape, device=self.device, inputs=[image["a"]], outputs=[image["bytes"]])
                out[camera.name] = {"rgb": image["bytes"].numpy().copy(), "depth": depth[slot].astype(np.float32)}
        return out
