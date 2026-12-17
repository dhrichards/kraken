import os

from setuptools import Extension, setup

setup(
    name="kraken",
    version="0.1.0",
    ext_modules=[
        Extension(
            "kraken.momentum._elastic3d",
            ["kraken/momentum/_elastic3d.c"],
            depends=["kraken/momentum/_principal.h"],
            libraries=["m"] if os.name == "posix" else [],
            optional=True,
        ),
        Extension(
            "kraken.momentum._multirate_material",
            ["kraken/momentum/_multirate_material.c"],
            depends=["kraken/momentum/_principal.h"],
            libraries=["m"] if os.name == "posix" else [],
            optional=True,
        ),
    ],
    install_requires=[
        'numpy',
        'mpi4py',
    ],

    classifiers=[
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: GPL-3.0 License',  
        'Operating System :: OS Independent',        
        'Programming Language :: Python :: 3',
    ],
)