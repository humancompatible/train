Certificates
============

For an overview with examples, see :doc:`../tutorials/certify_training`.

.. note::

   ``certify`` is experimental: its interface may change in later releases, for example when it is
   extended beyond networks with one hidden layer. This concerns the interface only, not the bounds it
   reports, which are checked as described in the tutorial.

Certification
-------------

.. autofunction:: humancompatible.train.certify.certify

.. autoclass:: humancompatible.train.certify.Report

Problems and models
-------------------

.. autoclass:: humancompatible.train.certify.ShallowProblem
   :no-members:

   .. automethod:: synthetic

   .. automethod:: objective

   .. automethod:: constraints

.. autofunction:: humancompatible.train.certify.network.network

.. autofunction:: humancompatible.train.certify.network.get_parameters

.. autofunction:: humancompatible.train.certify.network.set_parameters

Certificates and the checker
----------------------------

.. autoclass:: humancompatible.train.certify.Certificate
   :no-members:

   .. automethod:: save

   .. automethod:: load

   .. automethod:: problem

.. autodata:: humancompatible.train.certify.certificate.FORMAT

.. autofunction:: humancompatible.train.certify.check

.. autofunction:: humancompatible.train.certify.upper_bound

.. autoexception:: humancompatible.train.certify.CertificateError
