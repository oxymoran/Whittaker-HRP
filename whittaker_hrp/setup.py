"""
Whittaker-HRP package setup.
"""

from setuptools import setup, find_packages

setup(
    name='whittaker_hrp',
    version='0.1.0',
    description='ZPF Vacuum Inertia in Whittaker Scalar Basis',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'numpy>=1.20',
        'scipy>=1.6',
        'matplotlib>=3.3',
        'sympy>=1.8',
        'pytest>=6.0',
    ],
)
