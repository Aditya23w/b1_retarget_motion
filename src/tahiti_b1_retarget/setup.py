from setuptools import setup, find_packages
from glob import glob
import os

package_name = 'tahiti_b1_retarget'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'configs'), glob('configs/*.yaml')),
        (os.path.join('share', package_name, 'assets'), glob('assets/*.xml')),
    ],
    install_requires=[
        'setuptools',
        'numpy',
        'pyyaml',
        'torch',
        'smplx',
        'tqdm',
        'mujoco',
    ],
    zip_safe=True,
    maintainer='Aditya',
    maintainer_email='aditya@example.com',
    description='AMASS retargeting for Tahiti B1.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'tahiti-fit-shape = tahiti_b1_retarget.fit_shape:main',
            'tahiti-fit-motion = tahiti_b1_retarget.fit_motion:main',
            'tahiti-postprocess = tahiti_b1_retarget.postprocess:main',
            'tahiti-evaluate = tahiti_b1_retarget.evaluate:main',
            'tahiti-viz = tahiti_b1_retarget.viz_mujoco:main',
            'tahiti-build-mjcf = tahiti_b1_retarget.urdf_to_mjcf:main',
        ],
    },
)
