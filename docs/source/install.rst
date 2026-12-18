Installation
============

``humancompatible.train`` requires Python 3.11 or newer. We recommend installing it in a
virtual environment.

From PyPI
---------

.. code-block:: bash

   pip install humancompatible-train

This installs the package with its dependencies: PyTorch, NumPy, SciPy, and ``qpsolvers``
with the OSQP solver, which ``GhostSQP`` uses for its subproblems.

.. note::

   pip installs the default PyTorch build for your platform. For GPU support with a specific
   CUDA version, first install PyTorch following the
   `official instructions <https://pytorch.org/get-started/locally/>`__, then install
   ``humancompatible-train``.

To check the installation:

.. code-block:: bash

   python -c "from importlib.metadata import version; print(version('humancompatible-train'))"

Running the tutorials
---------------------

The :doc:`tutorials <tutorials/index>` load census data with ``folktables`` and plot with
``matplotlib``. The ``examples`` extra installs these packages, together with Jupyter
support:

.. code-block:: bash

   pip install "humancompatible-train[examples]"

From source
-----------

To install the development version:

.. code-block:: bash

   git clone https://github.com/humancompatible/train.git
   cd train
   pip install -e .
