"""Record the three contact phases from the pinned upstream TACTO DIGIT example."""
import argparse
from contextlib import ExitStack, chdir
from functools import partial
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / '.cache/upstream/tacto'
REVISION = 'a21d0c4626d74a546d94859226c2fea348babb6a'
sys.path.insert(0, str(ROOT / '.cache/upstream/digit-deps'))
if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import pybulletX as px
import tacto

PHASES = [('approach', 0.030), ('contact', 0.024), ('release', 0.030)]
STEPS = 120


def scene_frame(settings, ball_id):
    view = p.computeViewMatrixFromYawPitchRoll(settings.cameraTargetPosition, settings.cameraDistance,
                                               settings.cameraYaw, settings.cameraPitch, 0, 2)
    projection = p.computeProjectionMatrixFOV(52, 4 / 3, 0.005, 0.5)
    w, h, pixels, _, mask = p.getCameraImage(320, 240, view, projection, renderer=p.ER_TINY_RENDERER)
    if not np.any(np.asarray(mask) == ball_id):
        raise ValueError('The labelled sphere is outside the scene image')
    return np.asarray(pixels, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]


def record(output, show):
    examples = UPSTREAM / 'examples'
    revision = subprocess.check_output(['git', '-C', UPSTREAM, 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise ValueError(f'Expected official TACTO revision {REVISION}, found {revision}')
    subprocess.run(['git', '-C', UPSTREAM, 'diff', '--exit-code', 'HEAD', '--', 'examples', 'meshes'],
                   stdout=subprocess.DEVNULL, check=True)
    cfg = OmegaConf.load(examples / 'conf/digit.yaml')
    frames = []
    render_sensor, display_sensor = tacto.Sensor.render, tacto.Sensor.updateGUI
    panel = None
    step_seconds = None

    def remember_panel(upstream_panel):
        nonlocal panel, step_seconds
        panel = upstream_panel
        step_seconds = p.getPhysicsEngineParameters()['fixedTimeStep']

    def render_phase(sensor):
        if not frames:
            stack.callback(sensor.renderer.r.delete)
        _, z = PHASES[len(frames)]
        # Drive the very same fixed constraint that the official 6-DoF sliders update.
        target = [*cfg.object.base_position[:2], z]
        p.changeConstraint(panel.cid, target, [0, 0, 0, 1], maxForce=panel.max_force)
        for _ in range(STEPS):
            p.stepSimulation()
        sensor.renderer.conf.sensor.noise.color.std = 0
        return render_sensor(sensor)

    class RecordingComplete(Exception):
        pass

    def capture(sensor, colors, depths):
        phase, z = PHASES[len(frames)]
        ball = panel.robot.id
        force = sum(sensor.normal_forces['cam0'].values())
        contacts = p.getContactPoints(bodyA=sensor.cameras['cam0'].obj_id, bodyB=ball)
        np.testing.assert_allclose(force, sum(pt[9] for pt in contacts))
        rgb, depth = colors[0], depths[0]
        assert rgb.shape == (160, 120, 3) and depth.shape == rgb.shape[:2] and np.isfinite(depth).all()
        assert (force > 0) == (phase == 'contact')
        assert bool(contacts) == (phase == 'contact')
        assert (float(depth.max()) > 0) == (phase == 'contact')
        scene = scene_frame(cfg.pybullet_camera, ball)
        paths = {'vision': f'{phase}_scene.png', 'touch': f'{phase}_touch.png', 'depth': f'{phase}_depth.npy'}
        for key, array in [('vision', scene), ('touch', rgb)]:
            path = output / paths[key]
            Image.fromarray(array).save(path)
            with Image.open(path) as saved:
                np.testing.assert_array_equal(np.asarray(saved), array)
        np.save(output / paths['depth'], depth, allow_pickle=False)
        np.testing.assert_array_equal(np.load(output / paths['depth'], allow_pickle=False), depth)
        frames.append(dict(phase=phase, object='sphere_small', object_body_id=ball, target_z_m=z,
                           ball_position_m=list(panel.robot.get_base_pose()[0]),
                           step=STEPS * (len(frames) + 1), normal_force_n=force,
                           max_tactile_depth_m=float(depth.max()), **paths))
        if show:
            display_sensor(sensor, colors, depths)
            cv2.waitKey(600)
        if len(frames) == len(PHASES):
            raise RecordingComplete

    with chdir(examples), ExitStack() as stack:
        upstream_main = runpy.run_path('demo_pybullet_digit.py')['main'].__wrapped__
        stack.enter_context(patch.object(px, 'init', partial(px.init, mode=p.DIRECT)))
        stack.enter_context(patch.object(px.gui.PoseControlPanel, 'start', remember_panel))
        stack.enter_context(patch.object(px.utils.SimulationThread, 'start', lambda thread: None))
        stack.enter_context(patch.object(tacto.Sensor, 'render', render_phase))
        stack.enter_context(patch.object(tacto.Sensor, 'updateGUI', capture))
        try:
            upstream_main(cfg)
        except RecordingComplete:
            pass
        finally:
            if show:
                cv2.destroyAllWindows()
            if p.isConnected():
                p.disconnect()

    # Compare the saved RGB images, including release after real physical separation.
    loaded = []
    sheet = Image.new('RGB', (480, 208 * len(frames)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, frame in enumerate(frames):
        top = i * 208
        with Image.open(output / frame['touch']) as touch, Image.open(output / frame['vision']) as vision:
            loaded.append(np.array(touch))
            sheet.paste(vision.resize((240, 180)), (0, top + 24))
            sheet.paste(touch, (300, top + 30))
        draw.text((8, top + 4), f"{frame['phase']}    {frame['normal_force_n']:.2f} N    "
                  f"{frame['max_tactile_depth_m']*1000:.3f} mm", fill='black')
    difference = float(np.abs(loaded[1].astype(float) - loaded[0]).mean())
    assert difference > 0.01
    np.testing.assert_array_equal(loaded[0], loaded[2])
    sheet.save(output / 'phases.png')
    result = dict(status='passed', official_entry='examples/demo_pybullet_digit.py', revision=revision,
                  time_step_seconds=step_seconds, sphere_urdf=cfg.object.urdf_path, color_noise_std=0,
                  contact_rgb_mean_absolute_difference=difference, release_rgb_equals_approach=True,
                  readback_verified=True, frames=frames)
    (output / 'capture.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--show', action='store_true', help='Display the official tactile RGB/depth window')
    args = parser.parse_args()
    output = ROOT / 'outputs/lab1_acceptance/official_digit'
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        record(stage, args.show)
        for artifact in sorted(stage.iterdir(), key=lambda item: item.name == 'capture.json'):
            artifact.replace(output / artifact.name)
    print(output / 'capture.json')


if __name__ == '__main__':
    main()
