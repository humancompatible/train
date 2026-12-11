Certificates
============

The subpackage ``humancompatible.train.certify`` bounds the global minimum of small constrained
training problems and records a certificate of the lower bound. See the tutorial
:doc:`../tutorials/certify`.

Certification
-------------

.. autofunction:: humancompatible.train.certify.certify

.. autoclass:: humancompatible.train.certify.Report
    :members:

Problems
--------

.. autoclass:: humancompatible.train.certify.ShallowProblem
    :members: synthetic, objective, constraints, spec, from_spec, with_mode

Models
------

.. automodule:: humancompatible.train.certify.network
    :members: network, get_parameters, set_parameters, agreement

Certificates and the checker
----------------------------

.. autoclass:: humancompatible.train.certify.Certificate
    :members:

.. autofunction:: humancompatible.train.certify.check

.. autofunction:: humancompatible.train.certify.upper_bound

.. autofunction:: humancompatible.train.certify.assess

.. autoclass:: humancompatible.train.certify.CertificateError

Search
------

.. autofunction:: humancompatible.train.certify.solve

Global solvers
--------------

.. automodule:: humancompatible.train.certify.ibex
    :members: available, solve, check_pieces, evaluate

.. automodule:: humancompatible.train.certify.maingo
    :members: available, solve, check_pieces
