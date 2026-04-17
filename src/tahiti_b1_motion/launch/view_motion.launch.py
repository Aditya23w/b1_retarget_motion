"""Launch robot_state_publisher + motion_player + RViz2.

Example:
  ros2 launch tahiti_b1_motion view_motion.launch.py \
       motion_path:=/home/aditya/b1_ros2_ws/out/amass_raw.pkl
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    desc_pkg = get_package_share_directory('tahiti_b1_description')
    this_pkg = get_package_share_directory('tahiti_b1_motion')

    urdf_file = os.path.join(desc_pkg, 'urdf', 'tahiti_b1.urdf')
    rviz_config = os.path.join(this_pkg, 'rviz', 'view_motion.rviz')

    with open(urdf_file, 'r') as f:
        robot_description = f.read()

    default_motion = os.path.join(
        os.path.expanduser('~'), 'b1_ros2_ws', 'out', 'amass_raw.pkl')

    motion_path = LaunchConfiguration('motion_path')
    clip = LaunchConfiguration('clip')
    rate_scale = LaunchConfiguration('rate_scale')
    loop = LaunchConfiguration('loop')

    return LaunchDescription([
        DeclareLaunchArgument('motion_path', default_value=default_motion,
                              description='Path to retargeted motion pickle.'),
        DeclareLaunchArgument('clip', default_value='',
                              description='Clip name; empty = first clip.'),
        DeclareLaunchArgument('rate_scale', default_value='1.0',
                              description='Playback speed multiplier.'),
        DeclareLaunchArgument('loop', default_value='true',
                              description='Loop the clip.'),

        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': robot_description,
                'use_sim_time': False,
            }],
        ),

        Node(
            package='tahiti_b1_motion',
            executable='motion_player',
            name='motion_player',
            output='screen',
            parameters=[{
                'motion_path': motion_path,
                'urdf_path': urdf_file,
                'clip': clip,
                'rate_scale': rate_scale,
                'loop': loop,
            }],
        ),

        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config],
        ),
    ])
