"""Publish retargeted clip frames so RViz can render the motion.

Reads a pickle produced by ``tahiti_b1_retarget.fit_motion``, selects a
clip (first one by default), and for every frame publishes:

  - ``/joint_states``  (sensor_msgs/JointState)       — actuated joints
  - ``world -> pelvis`` TF (geometry_msgs/TransformStamped) — free base

at the clip's native fps scaled by ``rate_scale``. Default is to loop.

Joint name order is derived from the URDF at runtime (document order of
every revolute/continuous/prismatic joint) so it stays in sync with
``tahiti_b1_retarget.urdf_kin.UrdfChain``.
"""
from __future__ import annotations

import pickle
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster


_MOVING_JOINT_TYPES = {'revolute', 'continuous', 'prismatic'}


def _actuated_joints_in_urdf_order(urdf_path: Path) -> List[str]:
    root = ET.parse(str(urdf_path)).getroot()
    return [j.get('name') for j in root.findall('joint')
            if j.get('type') in _MOVING_JOINT_TYPES]


def _enforce_quat_hemisphere(q: np.ndarray) -> np.ndarray:
    # Flip signs so consecutive quats lie in the same hemisphere; prevents
    # tf2 slerp from taking the "long way" and producing visible jerks.
    out = q.copy()
    for i in range(1, out.shape[0]):
        if float(np.dot(out[i - 1], out[i])) < 0.0:
            out[i] = -out[i]
    return out


class MotionPlayer(Node):
    def __init__(self) -> None:
        super().__init__('motion_player')

        self.declare_parameter('motion_path', '')
        self.declare_parameter('urdf_path', '')
        self.declare_parameter('clip', '')
        self.declare_parameter('rate_scale', 1.0)
        self.declare_parameter('loop', True)
        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('base_frame', 'pelvis')

        motion_path = Path(self._pstr('motion_path'))
        urdf_path = Path(self._pstr('urdf_path'))
        clip_name = self._pstr('clip')
        rate_scale = float(self.get_parameter('rate_scale')
                           .get_parameter_value().double_value)
        self._loop = bool(self.get_parameter('loop')
                          .get_parameter_value().bool_value)
        self._world = self._pstr('world_frame')
        self._base = self._pstr('base_frame')

        if not motion_path.is_file():
            raise FileNotFoundError(f'motion_path not found: {motion_path}')
        if not urdf_path.is_file():
            raise FileNotFoundError(f'urdf_path not found: {urdf_path}')

        with motion_path.open('rb') as f:
            motions: Dict[str, dict] = pickle.load(f)
        if not motions:
            raise RuntimeError(f'no clips in {motion_path}')
        if not clip_name:
            clip_name = next(iter(motions))
        if clip_name not in motions:
            raise KeyError(
                f"clip '{clip_name}' not in {motion_path}. "
                f"available: {list(motions)}")
        clip = motions[clip_name]

        self._joint_names = _actuated_joints_in_urdf_order(urdf_path)
        self._dof_pos = np.asarray(clip['dof_pos'], dtype=np.float64)
        self._root_trans = np.asarray(clip['root_trans'], dtype=np.float64)
        self._root_rot = _enforce_quat_hemisphere(
            np.asarray(clip['root_rot'], dtype=np.float64))  # wxyz
        fps = float(clip.get('fps', 30.0))
        self._fps = fps
        self._rate_scale = float(rate_scale)
        self._T = int(self._dof_pos.shape[0])

        if self._dof_pos.shape[1] != len(self._joint_names):
            raise RuntimeError(
                f'clip has {self._dof_pos.shape[1]} dof columns but URDF has '
                f'{len(self._joint_names)} actuated joints')

        self._pub = self.create_publisher(JointState, 'joint_states', 10)
        self._tf = TransformBroadcaster(self)
        self._t = 0
        self._start_ns = self.get_clock().now().nanoseconds
        period = 1.0 / max(fps * rate_scale, 1e-3)
        self._timer = self.create_timer(period, self._tick)

        self.get_logger().info(
            f"playing '{clip_name}'  frames={self._T}  fps={fps:.1f}  "
            f"scale={rate_scale:.2f}  joints={len(self._joint_names)}  "
            f"loop={self._loop}")

    def _pstr(self, name: str) -> str:
        return self.get_parameter(name).get_parameter_value().string_value

    def _tick(self) -> None:
        t = self._t
        stamp = self._frame_stamp(t)

        js = JointState()
        js.header.stamp = stamp
        js.name = list(self._joint_names)
        js.position = self._dof_pos[t].tolist()
        self._pub.publish(js)

        w, x, y, z = self._root_rot[t]
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self._world
        tf.child_frame_id = self._base
        tf.transform.translation.x = float(self._root_trans[t, 0])
        tf.transform.translation.y = float(self._root_trans[t, 1])
        tf.transform.translation.z = float(self._root_trans[t, 2])
        tf.transform.rotation.w = float(w)
        tf.transform.rotation.x = float(x)
        tf.transform.rotation.y = float(y)
        tf.transform.rotation.z = float(z)
        self._tf.sendTransform(tf)

        self._t += 1
        if self._t >= self._T:
            if self._loop:
                self._t = 0
                self._start_ns = self.get_clock().now().nanoseconds
            else:
                self.get_logger().info('clip finished; exiting')
                self._timer.cancel()
                rclpy.shutdown()

    def _frame_stamp(self, t: int) -> TimeMsg:
        dt_ns = int(round(t * 1e9 / max(self._fps * self._rate_scale, 1e-3)))
        total_ns = self._start_ns + dt_ns
        msg = TimeMsg()
        msg.sec = int(total_ns // 1_000_000_000)
        msg.nanosec = int(total_ns % 1_000_000_000)
        return msg


def main() -> None:
    rclpy.init()
    node = MotionPlayer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
