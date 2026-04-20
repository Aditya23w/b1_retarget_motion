from setuptools import setup, find_packages

package_name = 'tahiti_b1_gui'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=[
        'setuptools',
        'PyQt5',
        'matplotlib',
        'numpy',
        'pyyaml',
    ],
    zip_safe=True,
    maintainer='Aditya',
    maintainer_email='aditya@example.com',
    description='PyQt5 GUI for the Tahiti B1 AMASS retargeting pipeline.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'tahiti_gui = tahiti_b1_gui.app:main',
        ],
    },
)
