from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup
setup(name="orbitsim", ext_modules=[Pybind11Extension("orbitsim", ["sim.cpp"])], py_modules=[])
