from setuptools import setup
from glob import glob
import os

package_name = 'tahiti_b1_retarget'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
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
            'fit_shape = tahiti_b1_retarget.fit_shape:main',
            'fit_motion = tahiti_b1_retarget.fit_motion:main',
            'postprocess = tahiti_b1_retarget.postprocess:main',
            'viz_mujoco = tahiti_b1_retarget.viz_mujoco:main',
        ],
    },
)
