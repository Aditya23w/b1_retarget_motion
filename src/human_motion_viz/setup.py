from setuptools import setup
from glob import glob
import os

package_name = 'human_motion_viz'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name, package_name + '.viewers'],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'configs'), glob('configs/*.yaml')),
    ],
    install_requires=[
        'setuptools',
        'numpy',
        'pyyaml',
        'torch',
        'smplx',
    ],
    zip_safe=True,
    maintainer='Aditya',
    maintainer_email='aditya@example.com',
    description='Standalone human-body visualizer for AMASS / SMPL motion clips.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'human-motion-viz = human_motion_viz.cli:main',
        ],
    },
)
