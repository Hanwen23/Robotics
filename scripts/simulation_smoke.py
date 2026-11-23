"""Exercise a PyBullet probe against a TACTO DIGIT and verify the recorded frames."""
import json
from importlib.metadata import version
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import tacto

TIME_STEP = 1 / 240
STEPS_PER_PHASE = 180
PHASES = [('approach', 0.010, 'no_contact'), ('contact', 0.024, 'contact'),
          ('release', 0.000, 'release')]


def build_scene(cid, sensor):
    # The fixed box's outer face coincides with the centre of the curved optical gel.
    gel = sensor.renderer.conf.sensor.gel
    face_x, face_y, face_z = gel.origin
    center = [face_x / 2, face_y, face_z]
    half_size = [face_x / 2, gel.width / 2, gel.height / 2]
    collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_size,
                                       collisionFramePosition=center, physicsClientId=cid)
    visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half_size, visualFramePosition=center,
                                 rgbaColor=[0.22, 0.38, 0.50, 1], physicsClientId=cid)
    pad = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision,
                            baseVisualShapeIndex=visual, physicsClientId=cid)
    sensor.add_camera(pad, [-1])
    path = str(ROOT / 'configs/probe.urdf')
    probe = p.loadURDF(path, [face_x + 0.030, face_y, face_z],
                       useFixedBase=True, physicsClientId=cid)
    sensor.add_object(path, probe)
    return pad, probe


def scene_image(cid):
    view = p.computeViewMatrix([0.088, -0.10, 0.068], [0.022, 0, 0.015], [0, 0, 1])
    projection = p.computeProjectionMatrixFOV(30, 320 / 240, 0.005, 0.5)
    width, height, rgba, _, mask = p.getCameraImage(
        320, 240, view, projection, renderer=p.ER_TINY_RENDERER, physicsClientId=cid)
    assert len(np.unique(mask)) >= 3, 'Expected a visible sensor, probe and background'
    return np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]


def run(cid, sensor, output):
    p.setTimeStep(TIME_STEP, physicsClientId=cid)
    # Noise-free frames make even small contact-induced changes measurable.
    sensor.renderer.conf.sensor.noise.color.std = 0
    pad, probe = build_scene(cid, sensor)
    phases = {}
    images = {}
    depths = {}
    for phase, target, stem in PHASES:
        p.setJointMotorControl2(probe, 0, p.POSITION_CONTROL, targetPosition=target,
                                maxVelocity=0.05, force=30, physicsClientId=cid)
        for _ in range(STEPS_PER_PHASE):
            p.stepSimulation(physicsClientId=cid)
        contacts = p.getContactPoints(pad, probe, physicsClientId=cid)
        normal_force = sum(point[9] for point in contacts)
        (rgb,), (depth,) = sensor.render()
        np.testing.assert_allclose(sum(sensor.normal_forces['cam0'].values()), normal_force)
        assert rgb.shape == (160, 120, 3) and rgb.dtype == np.uint8
        assert depth.shape == rgb.shape[:2] and np.isfinite(depth).all()
        images[phase], depths[phase] = rgb, depth
        phases[phase] = {
            'probe_travel_m': p.getJointState(probe, 0, physicsClientId=cid)[0],
            'contacts': len(contacts), 'normal_force_n': normal_force,
            'max_tactile_depth_m': float(depth.max()),
            'rgb': f'tacto_{stem}.png', 'depth': f'tacto_{stem}_depth.npy',
        }
        if phase == 'contact':
            overview = scene_image(cid)

    for phase in ('approach', 'release'):
        assert phases[phase]['contacts'] == 0 and phases[phase]['normal_force_n'] == 0
        assert np.count_nonzero(depths[phase]) == 0
    assert phases['contact']['contacts'] > 0 and phases['contact']['normal_force_n'] > 0
    assert phases['contact']['max_tactile_depth_m'] > 0
    np.testing.assert_array_equal(images['approach'], images['release'])
    difference = float(np.abs(images['contact'].astype(float) - images['approach']).mean())
    assert difference > 0.01, 'Contact did not produce a visible tactile response'

    for phase, record in phases.items():
        image_path, depth_path = output / record['rgb'], output / record['depth']
        Image.fromarray(images[phase]).save(image_path)
        np.save(depth_path, depths[phase], allow_pickle=False)
        with Image.open(image_path) as saved:
            np.testing.assert_array_equal(np.asarray(saved), images[phase])
        np.testing.assert_array_equal(np.load(depth_path, allow_pickle=False), depths[phase])
    Image.fromarray(overview).save(output / 'pybullet_scene.png')
    steps = len(PHASES) * STEPS_PER_PHASE
    return {
        'status': 'passed', 'physics': f"PyBullet {version('pybullet')}",
        'tactile_renderer': f'TACTO {tacto.__version__} DIGIT Sensor',
        'physics_steps': steps, 'simulation_time_seconds': steps * TIME_STEP,
        'phases': phases, 'rgb_shape': list(images['contact'].shape),
        'contact_vs_no_contact_rgb_mean_absolute_difference': difference,
        'checks': ['approach_without_contact', 'positive_normal_force', 'positive_tactile_depth',
                   'contact_changes_rgb', 'release_restores_baseline', 'rgb_and_depth_readback',
                   'pybullet_scene_render'],
    }


def main():
    output = ROOT / 'outputs'
    output.mkdir(exist_ok=True)
    cid = p.connect(p.DIRECT)
    try:
        sensor = tacto.Sensor(width=120, height=160, visualize_gui=False, cid=cid)
        try:
            report = run(cid, sensor, output)
        finally:
            sensor.renderer.r.delete()
    finally:
        p.disconnect(cid)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    (output / 'simulation_report.json').write_text(serialized + '\n')
    print(serialized)


if __name__ == '__main__':
    main()
