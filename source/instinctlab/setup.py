"""Installation script for the 'instinctlab' python package."""

import os
import toml

from setuptools import find_packages, setup

# Obtain the extension data from the extension.toml file
EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
# Read the extension.toml file
EXTENSION_TOML_DATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    "psutil",
    "pytorch_kinematics",
    "joblib",
    "debugpy",
    "snakeviz",
    "trimesh[all]",
    "scikit-learn",
    "opencv-python",
    "pyvista",
]

# Installation operation
setup(
    name="instinctlab",
    packages=find_packages(),
    author=EXTENSION_TOML_DATA["package"]["author"],
    maintainer=EXTENSION_TOML_DATA["package"]["maintainer"],
    url=EXTENSION_TOML_DATA["package"]["repository"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    install_requires=INSTALL_REQUIRES,
    license="MIT",
    include_package_data=True,
    package_data={
        "instinctlab": [
            "assets/resources/unitree_g1/urdf/*.urdf",
            "assets/resources/unitree_g1/meshes/*.STL",
            "assets/resources/unitree_g1/meshes/*.stl",
            "assets/resources/unitree_g1/official_rev10/*.urdf",
            "assets/resources/unitree_g1/official_rev10/meshes/*.STL",
            "assets/resources/unitree_g1/official_rev10/meshes/*.stl",
            "tasks/shadowing/beyondmimic/config/g1/motions/vault/*.npz",
            "tasks/shadowing/beyondmimic/config/g1/motions/vault/*.yaml",
            "tasks/shadowing/beyondmimic/config/g1/motions/parkour/README.md",
            "tasks/shadowing/beyondmimic/config/g1/motions/parkour/*/*",
        ],
    },
    python_requires=">=3.11",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.11",
        "Isaac Sim :: 5.1.0",
    ],
    zip_safe=False,
)
