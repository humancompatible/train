API Reference
=============

The public API of ``humancompatible.train``, generated from the source docstrings.

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: :octicon:`stack;1.5em` Dual optimizers
      :link: dual_optimizers
      :link-type: doc

      Primal-dual methods that pair with any PyTorch optimizer.

      .. card-footer::

         ``.dual_optim``

   .. grid-item-card:: :octicon:`git-branch;1.5em` SQP methods
      :link: sqp
      :link-type: doc

      Stochastic ghost-penalty sequential quadratic programming.

      .. card-footer::

         ``.sqp.ghost``

   .. grid-item-card:: :octicon:`law;1.5em` Fairness utilities
      :link: utils
      :link-type: doc

      Pre-implemented fairness constraints and group-aware batch samplers.

      .. card-footer::

         ``.fairness``

.. toctree::
   :hidden:

   Dual Optimizers <dual_optimizers>
   SQP Methods <sqp>
   Fairness Utilities <utils>
