Tutorials
=========

Guides to the theory and the main APIs, and complete examples you can run.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: :octicon:`book;1.5em` Constrained optimization overview
      :link: copt_overview
      :link-type: doc

      The constrained problem, its stochastic estimates, primal-dual updates, and how the
      package implements them.

   .. grid-item-card:: :octicon:`rocket;1.5em` Getting started
      :link: basic_usage
      :link-type: doc

      Train a classifier under a demographic parity constraint with ``ALM``.

   .. grid-item-card:: :octicon:`git-branch;1.5em` Ghost-penalty SQP
      :link: ghost_sqp_fairness
      :link-type: doc

      Solve the same fairness problem with stochastic sequential quadratic programming.

   .. grid-item-card:: :octicon:`law;1.5em` Fairness constraints and samplers
      :link: fairness
      :link-type: doc

      The pre-implemented fairness constraints, what they return, and batch
      samplers that control group composition.

   .. grid-item-card:: :octicon:`beaker;1.5em` Physics-informed networks
      :link: learn_PDE
      :link-type: doc

      Solve a Poisson equation with the boundary conditions as constraints.

   .. grid-item-card:: :octicon:`share-android;1.5em` DAG structure learning
      :link: learn_DAG
      :link-type: doc

      Recover a causal graph from data, with acyclicity as an equality constraint.

   .. grid-item-card:: :octicon:`server;1.5em` Data-parallel training
      :link: ddp
      :link-type: doc

      Train with ``DistributedDataParallel`` while every rank keeps identical multipliers.

   .. grid-item-card:: :octicon:`stack;1.5em` Gradient accumulation
      :link: grad_accumulation
      :link-type: doc

      Emulate a large batch by accumulating over micro-batches, multipliers included.

   .. grid-item-card:: :octicon:`tools;1.5em` Custom dual optimizers
      :link: custom_algorithms
      :link-type: doc

      Implement your own primal-dual method by subclassing ``DualOptimizer``.

   .. grid-item-card:: :octicon:`shield-check;1.5em` Certificates of global optimality
      :link: certify_training
      :link-type: doc

      Bound the global minimum of a small training problem, with a certificate that
      anyone can check.

.. toctree::
   :hidden:
   :maxdepth: 1

   Constrained Optimization Overview <copt_overview>
   Getting Started <basic_usage>
   Ghost-Penalty SQP <ghost_sqp_fairness>
   Fairness Constraints and Samplers <fairness>
   Physics-Informed Networks <learn_PDE>
   DAG Structure Learning <learn_DAG>
   Data-Parallel Training <ddp>
   Gradient Accumulation <grad_accumulation>
   Custom Dual Optimizers <custom_algorithms>
   Certificates of Global Optimality <certify_training>
