'''
Created on 1 June 2021
@author: Sambit Giri
Setup script
'''

from setuptools import setup, find_packages
#from distutils.core import setup

BCemu_link = 'https://github.com/sambit-giri/BCemu.git'

# Read requirements from requirements.txt
with open('requirements.txt') as f:
    requirements = f.read().splitlines()

setup(name='BCemu',
      version='2.1.0',
      description='Using emulators to implement baryonic effects.',
      url=BCemu_link,
      author='Sambit Giri',
      author_email='sambit.giri@gmail.com',
      packages=find_packages("src"),
      package_dir={"": "src"},
      package_data={'BCemu': [
          'input_data/README.rst',
          'input_data/galaxy_clusters_gas_constraints.xlsx',
      ]},
      install_requires=requirements,
      extras_require={
          'spectra': ['camb>=1.6.6'],
          'test': ['pytest'],
          # differentiable backends of BCemu2025 (backend='jax' / backend='torch')
          'jax': ['jax', 'flax'],
          'torch': ['torch'],
          # only to load the original smt pickles of BCemu2021 (comparison tests)
          'legacy2021': ['smt==1.0.0'],
      },
      # zip_safe=False,
      include_package_data=True,
      long_description=open('README.md').read(),
      long_description_content_type='text/markdown',
      )
