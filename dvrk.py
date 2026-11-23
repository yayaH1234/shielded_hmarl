"""dvrk.py -- the da Vinci Research Kit (dVRK) arms of the experiment: kinematics (numpy) and the MuJoCo scene.

Arms        PSM (patient-side manipulator with a Large Needle Driver) and ECM (endoscope camera manipulator) as
            modelled by SurRoL (Xu et al. 2021; files in dvrk_models/, MIT licence): remote centre of motion (RCM),
            joint limits and tip offset are those of SurRoL's psm.urdf and ecm.urdf, and selftest.py checks the
            kinematics below against those files through MuJoCo.
Kinematics  the first three joints of each arm, yaw q1 and pitch q2 about the RCM and insertion q3 along the instrument,
            with the wrist straight: tip = RCM + (q3 + off) R u(q1, q2), R the arm's base orientation. Lengths in cm.
              PSM  u = ( sin q1 cos q2, -sin q2, -cos q1 cos q2),  off = 0.37 cm
              ECM  u = (-sin q2, -sin q1 cos q2, -cos q1 cos q2),  off = 2.07 cm
            Each arm's base is turned so that its RCM lies on its port and the arm extends outward, away from the
            patient's centre; at q = 0 the instrument points straight down.
Scene       a MuJoCo model of the team (n PSMs and the ECM, SurRoL's meshes; forbidden zones as spheres), placed like
            the environment: Scene.update() mirrors an environment state and counts link-level contacts between
            different arms (inside the body: below the ports; outside: the parallelograms and carriages above them)
            and between any arm and a forbidden zone; Scene.render() draws figures. SurRoL's PSM gives collision
            geometry only to the last 2 cm of the instrument (wrist and jaws), so every link's mesh is used here, as
            MuJoCo's convex hull of it: conservative for the non-convex parallelogram links. mujoco is imported only
            by Scene.
"""
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, 'dvrk_models')

# From SurRoL's URDF files: rcm, the RCM in the arm's base frame (m); yaw, pitch (rad) and ins (cm) joint limits;
# off, the tip's depth beyond the RCM at zero insertion (cm). outward: the base's yaw minus the port's azimuth.
ARMS = {
    'psm': dict(rcm=(0.0, 0.4864, 0.0), yaw=(-1.5883, 1.5883), pitch=(-0.9251, 0.9251), ins=(0.0, 24.0), off=0.37,
                outward=math.pi / 2),
    'ecm': dict(rcm=(0.6126, 0.0, 0.1016), yaw=(-1.5708, 1.5708), pitch=(-0.784, 1.158), ins=(0.0, 25.4), off=2.07,
                outward=math.pi),
}
# The mimic joints of the parallelogram: each follows the pitch joint with this sign (SurRoL's psm.py and ecm.urdf).
PITCH_MIMIC = {
    'psm': {'pitch_end': 1, 'pitch_back': 1, 'pitch_bottom': -1, 'pitch_top': -1, 'pitch_front': 1},
    'ecm': {'pitch_end': 1, 'pitch_front': 1, 'pitch_bottom': -1, 'pitch_top': -1, 'pitch_back': 1},
}
# Links with collision geometry in Scene: the instrument (shaft, wrist, jaws; the ECM's endoscope) and the moving
# links above the port (carriage, parallelogram). The bases and yaw links stay far apart and are left out.
CONTACT_LINKS = {
    'psm': ('main_insertion_link', 'main_insertion_link_2', 'main_insertion_link_3', 'tool_roll_link',
            'tool_pitch_link', 'tool_yaw_link', 'tool_gripper1_link', 'tool_gripper2_link', 'pitch_end_link',
            'pitch_back_link', 'pitch_bottom_link', 'pitch_top_link', 'pitch_front_link'),
    'ecm': ('main_insertion_link', 'tool_link', 'pitch_end_link', 'pitch_back_link', 'pitch_bottom_link',
            'pitch_top_link', 'pitch_front_link'),
}


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def direction(kind, q1, q2):
    """Unit instrument direction, RCM to tip, in the arm's base frame."""
    c2 = math.cos(q2)
    if kind == 'psm':
        return np.array([math.sin(q1) * c2, -math.sin(q2), -math.cos(q1) * c2])
    return np.array([-math.sin(q2), -math.sin(q1) * c2, -math.cos(q1) * c2])


def angles(kind, u):
    """(q1, q2) of a unit direction u in the base frame (the inverse of direction(), |q2| < 90 degrees)."""
    if kind == 'psm':
        return math.atan2(u[0], -u[2]), math.asin(max(-1.0, min(1.0, -u[1])))
    return math.atan2(-u[1], -u[2]), math.asin(max(-1.0, min(1.0, -u[0])))


class Mount:
    """One arm on its port: kind 'psm' or 'ecm', port (the RCM, cm, environment frame), azimuth of the port (rad).
    ins_min: the smallest tip depth beyond the RCM the task allows (cm), so the wrist stays out of the cannula."""

    def __init__(self, kind, port, azimuth, ins_min=0.0):
        a = ARMS[kind]
        self.kind, self.port, self.azimuth = kind, np.asarray(port, float), float(azimuth)
        self.yaw = self.azimuth + a['outward']
        self.R = rotz(self.yaw)
        self.off = a['off']
        self.lo = np.array([a['yaw'][0], a['pitch'][0], max(a['ins'][0], ins_min - a['off'])])
        self.hi = np.array([a['yaw'][1], a['pitch'][1], a['ins'][1]])

    def ik(self, tip):
        """Joint values (q1, q2, q3) that put the tip at `tip` (cm), wrist straight."""
        v = self.R.T @ (np.asarray(tip, float) - self.port)
        L = math.sqrt(float(v @ v))
        if L < 1e-9:
            return np.array([0.0, 0.0, -self.off])
        q1, q2 = angles(self.kind, v / L)
        return np.array([q1, q2, L - self.off])

    def fk(self, q):
        return self.port + (q[2] + self.off) * (self.R @ direction(self.kind, q[0], q[1]))

    def within(self, q, tol=1e-9):
        return bool(np.all(q >= self.lo - tol) and np.all(q <= self.hi + tol))

    def project(self, p, lo, hi, iters=40):
        """The reachable tip nearest p in the alternating sense: the cavity box [lo, hi] and the joint limits applied
        in turn until both hold. A point that already satisfies both is returned unchanged, so the projection is
        idempotent on the states it produces (the shield's guarantee needs that)."""
        p = np.clip(np.asarray(p, float), lo, hi)
        for _ in range(iters):
            q = self.ik(p)
            if self.within(q):
                return p
            p = np.clip(self.fk(np.clip(q, self.lo, self.hi)), lo, hi)
        return p

    def project_many(self, X, lo, hi):
        """project() for an array of points (..., 3): the joint limits are tested for all points at once, and only the
        points outside them go through project() (identical results)."""
        X = np.clip(np.asarray(X, float), lo, hi)
        flat = X.reshape(-1, 3)
        v = (flat - self.port) @ self.R                       # rows: R^T (x - port)
        L = np.sqrt((v * v).sum(1))
        u = v / np.maximum(L, 1e-9)[:, None]
        if self.kind == 'psm':
            q1, q2 = np.arctan2(u[:, 0], -u[:, 2]), np.arcsin(np.clip(-u[:, 1], -1.0, 1.0))
        else:
            q1, q2 = np.arctan2(-u[:, 1], -u[:, 2]), np.arcsin(np.clip(-u[:, 0], -1.0, 1.0))
        q = np.stack([q1, q2, L - self.off], 1)
        bad = (L < 1e-9) | np.any(q < self.lo - 1e-9, 1) | np.any(q > self.hi + 1e-9, 1)
        out = flat.copy()
        for k in np.flatnonzero(bad):
            out[k] = self.project(flat[k], lo, hi)
        return out.reshape(X.shape)

    def base_pose_m(self):
        """MuJoCo placement of the arm's base: position (m) and quaternion (w, x, y, z)."""
        rcm = np.asarray(ARMS[self.kind]['rcm'], float)
        pos = self.port / 100.0 - self.R @ rcm
        return pos, np.array([math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2)])


# ================================================================== MuJoCo scene
def _urdf_spec(kind):
    """SurRoL's URDF as a MuJoCo spec: meshes from dvrk_models/<kind>/, every body kept (no fusing), visual meshes kept,
    masses bounded (some links have none; only kinematics and contacts are used here)."""
    import mujoco
    path = os.path.join(MODELS, kind, kind + '.urdf')
    with open(path) as f:
        txt = f.read()
    meshdir = os.path.join(MODELS, kind).replace(os.sep, '/')
    opts = ('<mujoco><compiler strippath="false" discardvisual="false" fusestatic="false" meshdir="%s" '
            'boundmass="0.001" boundinertia="1e-6" balanceinertia="true"/></mujoco>' % meshdir)
    txt = re.sub(r'(<robot[^>]*>)', lambda mt: mt.group(1) + opts, txt, count=1)
    return mujoco.MjSpec.from_string(txt)


ZONE_BIT = 1 << 12


class Scene:
    """MuJoCo model of the arms of an environment (its mounts: n PSMs, then the ECM) and up to `max_zones` forbidden
    zones (mocap spheres of radius zone_r, cm). lo, hi: the cavity box (cm), drawn as a translucent box."""

    def __init__(self, mounts, max_zones=4, zone_r=1.0, lo=None, hi=None):
        import mujoco
        self.mj = mujoco
        self.mounts = list(mounts)
        world = mujoco.MjSpec()
        world.visual.global_.offwidth, world.visual.global_.offheight = 1600, 1200
        world.visual.headlight.ambient = [0.45, 0.45, 0.45]
        world.visual.headlight.diffuse = [0.55, 0.55, 0.55]
        world.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                          builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[1.0, 1.0, 1.0],
                          rgb2=[0.86, 0.89, 0.93], width=256, height=256)
        world.worldbody.add_light(pos=[0.0, 0.0, 2.0], dir=[0.0, 0.0, -1.0], diffuse=[0.5, 0.5, 0.5])
        if lo is not None:
            c, h = (np.asarray(lo) + np.asarray(hi)) / 200.0, (np.asarray(hi) - np.asarray(lo)) / 200.0
            world.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=c, size=h, rgba=[0.93, 0.62, 0.58, 0.18],
                                     contype=0, conaffinity=0)
        all_arms = (1 << len(self.mounts)) - 1
        for k, mt in enumerate(self.mounts):
            # collision filter, set before compiling (MuJoCo builds convex hulls only for colliding meshes): one bit
            # per arm, so only different arms, and the zones, are tested against each other
            child = _urdf_spec(mt.kind)
            for b in child.bodies:
                link = b.name[len(mt.kind) + 1:]
                for g in b.geoms:
                    if link == 'remote_center_link':         # SurRoL's red marker sphere, not a link
                        g.rgba = [0.2, 0.2, 0.2, 0.0]
                    used = link in CONTACT_LINKS[mt.kind] and g.group == 1 and g.type == mujoco.mjtGeom.mjGEOM_MESH
                    g.contype = (1 << k) if used else 0
                    g.conaffinity = ((all_arms & ~(1 << k)) | ZONE_BIT) if used else 0
            pos, quat = mt.base_pose_m()
            frame = world.worldbody.add_frame(pos=pos, quat=quat)
            world.attach(child, prefix='a%d_' % k, frame=frame)
        self.zone_bodies = []
        for z in range(max_zones):
            b = world.worldbody.add_body(name='zone%d' % z, mocap=True, pos=[0.0, 0.0, -1.0 - z])
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[zone_r / 100.0, 0.0, 0.0], rgba=[0.95, 0.55, 0.05, 0.6],
                       contype=ZONE_BIT, conaffinity=all_arms)
            self.zone_bodies.append('zone%d' % z)
        for k in range(len(self.mounts)):                 # target markers for figures (no collision)
            b = world.worldbody.add_body(name='marker%d' % k, mocap=True, pos=[0.0, 0.0, -2.0 - k])
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.003, 0.0, 0.0], rgba=[0.1, 0.65, 0.3, 0.9],
                       contype=0, conaffinity=0)
        m = world.compile()
        self.m, self.d = m, mujoco.MjData(m)
        self.arm_of_geom = np.full(m.ngeom, -1)
        for g in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ''
            mm = re.match(r'a(\d+)_(psm|ecm)_', name)
            if mm and m.geom_contype[g]:
                self.arm_of_geom[g] = int(mm.group(1))
        self.zone_geom = {int(m.body_geomadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)]): z
                          for z, n in enumerate(self.zone_bodies)}
        self.zone_mocap = [int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)])
                           for n in self.zone_bodies]
        self.marker_mocap = [int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'marker%d' % k)])
                             for k in range(len(self.mounts))]
        self.qadr = []
        for k, mt in enumerate(self.mounts):
            def adr(j, k=k, kind=mt.kind):
                return int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'a%d_%s_%s_joint'
                                                           % (k, kind, j))])
            self.qadr.append(dict(yaw=adr('yaw'), ins=adr('main_insertion'),
                                  pitch=[(adr(j), s) for j, s in PITCH_MIMIC[mt.kind].items()]))
        self.port_z = min(mt.port[2] for mt in self.mounts) / 100.0

    def set_joints(self, k, q):
        """Arm k at joint values q = (q1, q2, q3 in cm), the parallelogram's mimic joints set with it."""
        a = self.qadr[k]
        self.d.qpos[a['yaw']] = q[0]
        for adr, s in a['pitch']:
            self.d.qpos[adr] = s * q[1]
        self.d.qpos[a['ins']] = q[2] / 100.0

    def update(self, tips, zones=(), markers=()):
        """Mirror a state: tips (n_arms, 3) and zone centres (K, 3), in cm; markers: points (cm) drawn as small green
        spheres (figures only). Returns the contacts found: dict(inside=set of arm pairs touching below the ports,
        outside=set of pairs touching above them, zone=set of (arm, zone) pairs)."""
        mj, m, d = self.mj, self.m, self.d
        for k, mt in enumerate(self.mounts):
            self.set_joints(k, mt.ik(tips[k]))
        for z, mid in enumerate(self.zone_mocap):
            d.mocap_pos[mid] = np.asarray(zones[z], float) / 100.0 if z < len(zones) else (0.0, 0.0, -1.0 - z)
        for k, mid in enumerate(self.marker_mocap):
            d.mocap_pos[mid] = np.asarray(markers[k], float) / 100.0 if k < len(markers) else (0.0, 0.0, -2.0 - k)
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        out = dict(inside=set(), outside=set(), zone=set())
        for c in d.contact[:d.ncon]:
            if c.dist >= 0.0:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            k1, k2 = int(self.arm_of_geom[g1]), int(self.arm_of_geom[g2])
            if k1 >= 0 and k2 >= 0:
                out['inside' if c.pos[2] < self.port_z else 'outside'].add((min(k1, k2), max(k1, k2)))
            elif k1 >= 0 and g2 in self.zone_geom:
                out['zone'].add((k1, self.zone_geom[g2]))
            elif k2 >= 0 and g1 in self.zone_geom:
                out['zone'].add((k2, self.zone_geom[g1]))
        return out

    def render(self, width=640, height=480, lookat=(0.0, 0.0, 0.06), distance=0.5, azimuth=120.0, elevation=-30.0):
        """An RGB image (height, width, 3) of the current state from a free camera (lookat in m)."""
        mj = self.mj
        if not hasattr(self, '_renderer') or self._renderer.width != width or self._renderer.height != height:
            self._renderer = mj.Renderer(self.m, height, width)
        cam = mj.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        self._renderer.update_scene(self.d, camera=cam)
        return self._renderer.render()

    def link_positions(self, k, names=('remote_center_link', 'tool_tip_link', 'tip_link')):
        """World positions (cm) of named links of arm k that exist (the self-test compares them with Mount.fk)."""
        mj, m = self.mj, self.m
        out = {}
        for n in names:
            b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'a%d_%s_%s' % (k, self.mounts[k].kind, n))
            if b >= 0:
                out[n] = 100.0 * self.d.xpos[b].copy()
        return out
