:html_theme.sidebar_secondary.remove: true

humancompatible.train
=====================

.. container:: hc-hero

   .. container:: hc-hero-inner

      .. container:: hc-hero-copy

         .. rst-class:: hc-eyebrow

         Constrained learning for PyTorch · v\ |release|

         .. raw:: html

            <h1 class="hc-hero-title">Train neural networks that <span class="hc-grad">respect your constraints</span></h1>
            <p class="hc-hero-lead">
              Stochastic Lagrangian and SQP methods for PyTorch. Add fairness, safety or
              physical constraints to an existing training loop with a few lines of code.
            </p>
            <div class="hc-hero-actions">
              <a class="hc-btn hc-btn--primary" href="tutorials/basic_usage.html">Get started <span aria-hidden="true">&rarr;</span></a>
              <a class="hc-btn hc-btn--secondary" href="tutorials/index.html">Tutorials</a>
              <a class="hc-btn hc-btn--secondary" href="https://github.com/humancompatible/train">GitHub</a>
            </div>

         .. code-block:: text
            :class: hc-install

            pip install humancompatible-train

      .. container:: hc-hero-visual

         .. raw:: html

            <div class="hc-window" aria-label="Example training loop">
              <div class="hc-window-bar"><i></i><i></i><i></i><span>train.py</span></div>
            <pre class="hc-window-code"><span class="k">from</span> humancompatible.train.dual_optim <span class="k">import</span> ALM
            <span class="k">from</span> humancompatible.train.fairness <span class="k">import</span> demographic_parity

            optimizer = torch.optim.<span class="f">AdamW</span>(model.<span class="f">parameters</span>())
            <span class="c"># 2 groups &rarr; 2 pairwise gaps, one multiplier each</span>
            dual = <span class="f">ALM</span>(m=<span class="n">2</span>, lr=<span class="n">0.01</span>, is_ineq=<span class="k">True</span>)

            <span class="k">for</span> x, group, y <span class="k">in</span> loader:
                optimizer.<span class="f">zero_grad</span>()
                logit = <span class="f">model</span>(x)
                loss = <span class="f">criterion</span>(logit, y)
                <span class="c"># group positive rates may differ by at most 0.05</span>
                gaps = <span class="f">demographic_parity</span>(logit.<span class="f">sigmoid</span>(), group) - <span class="n">0.05</span>

                <span class="hl">lagrangian = dual.<span class="f">update_forward</span>(loss, gaps)</span>
                <span class="hl">lagrangian.<span class="f">backward</span>()</span>      <span class="c"># instead of loss.backward()</span>
                optimizer.<span class="f">step</span>()</pre>
            </div>


Why humancompatible.train
-------------------------

.. rst-class:: hc-lead

Constraints are part of the problem statement, not a penalty to tune by hand.
The library keeps the PyTorch workflow you already have and handles the multipliers for you.

.. grid:: 1 2 3 3
   :gutter: 3
   :class-container: hc-features

   .. grid-item-card:: :octicon:`plug;1.5em` Drop-in for PyTorch

      Dual optimizers sit next to any ``torch.optim`` optimizer. Compute the
      Lagrangian, call ``backward()``, and step as usual.

   .. grid-item-card:: :octicon:`arrow-switch;1.5em` Interchangeable and extensible

      ``ALM``, ``iALM``, ``PBM`` and ``nuPI`` share one interface, so comparing
      algorithms means changing a single line. A new method only needs
      :doc:`two methods overridden <tutorials/custom_algorithms>`.

   .. grid-item-card:: :octicon:`pulse;1.5em` Built for mini-batch constraints

      Constraints such as a fairness gap are expectations over the data, so each
      mini-batch only gives a noisy estimate. The methods are designed for this
      stochastic setting.

   .. grid-item-card:: :octicon:`git-branch;1.5em` Beyond Lagrangians

      ``GhostSQP`` applies stochastic sequential quadratic programming to
      nonconvex problems with expectation inequality constraints.

   .. grid-item-card:: :octicon:`law;1.5em` Pre-implemented fairness constraints

      ``demographic_parity``, ``equal_opportunity``, ``fpr_parity`` and
      ``loss_parity`` turn predictions and group labels into constraint values for
      any number of groups, ready to pass to a dual optimizer.

   .. grid-item-card:: :octicon:`server;1.5em` Distributed-ready

      Pass a process group and constraint values are averaged across workers,
      so every replica keeps identical multipliers.


Algorithms
----------

.. rst-class:: hc-lead

Each method is implemented from its paper and exposed through the same PyTorch-style API.

.. list-table::
   :header-rows: 1
   :widths: 38 22 40
   :class: hc-table

   * - Method
     - Class
     - Reference
   * - Augmented Lagrangian method
     - :class:`~humancompatible.train.dual_optim.ALM`
     - `Hestenes (1969) <https://doi.org/10.1007/BF00927673>`__, Powell (1969),
       `Rockafellar (1973) <https://doi.org/10.1007/BF01580138>`__
   * - Stochastic inexact augmented Lagrangian (Stoc-iALM)
     - :class:`~humancompatible.train.dual_optim.iALM`
     - `arXiv:2212.09513 <https://arxiv.org/abs/2212.09513>`__
   * - Stochastic penalty-barrier method (SPBM)
     - :class:`~humancompatible.train.dual_optim.PBM`
     - `arXiv:2605.18618 <https://arxiv.org/abs/2605.18618>`__
   * - PI-controlled multipliers
     - :class:`~humancompatible.train.dual_optim.nuPI`
     - `arXiv:2406.04558 <https://doi.org/10.48550/arXiv.2406.04558>`__
   * - Stochastic ghost-penalty SQP
     - :class:`~humancompatible.train.sqp.ghost.GhostSQP`
     - `arXiv:2307.02943 <https://arxiv.org/abs/2307.02943>`__


Examples
--------

.. rst-class:: hc-lead

Start from one of the tutorials.

.. grid:: 1 2 3 3
   :gutter: 3
   :class-container: hc-examples

   .. grid-item-card:: Fair income classification
      :link: tutorials/basic_usage
      :link-type: doc

      Demographic parity on U.S. Census data with ``ALM``.

      .. card-footer::

         Tutorial :octicon:`arrow-right`

   .. grid-item-card:: Ghost-penalty SQP
      :link: tutorials/ghost_sqp_fairness
      :link-type: doc

      The same fairness task solved with stochastic SQP instead of a dual optimizer.

      .. card-footer::

         Tutorial :octicon:`arrow-right`

   .. grid-item-card:: Physics-informed networks
      :link: tutorials/learn_PDE
      :link-type: doc

      Solve a variable-coefficient Poisson equation with boundary conditions as constraints.

      .. card-footer::

         Tutorial :octicon:`arrow-right`

   .. grid-item-card:: DAG structure learning
      :link: tutorials/learn_DAG
      :link-type: doc

      Learn a directed acyclic graph from data under an acyclicity constraint.

      .. card-footer::

         Tutorial :octicon:`arrow-right`

   .. grid-item-card:: Data-parallel training
      :link: tutorials/ddp
      :link-type: doc

      Train with ``DistributedDataParallel`` while every rank keeps identical multipliers.

      .. card-footer::

         Tutorial :octicon:`arrow-right`

   .. grid-item-card:: Gradient accumulation
      :link: tutorials/grad_accumulation
      :link-type: doc

      Emulate a large batch with micro-batches, multipliers included.

      .. card-footer::

         Tutorial :octicon:`arrow-right`

   .. grid-item-card:: Your own dual optimizer
      :link: tutorials/custom_algorithms
      :link-type: doc

      Implement a new primal-dual method by subclassing ``DualOptimizer``.

      .. card-footer::

         Tutorial :octicon:`arrow-right`

   .. grid-item-card:: Certificates of global optimality
      :link: tutorials/certify_training
      :link-type: doc

      Bound how far a model trained with ``ALM`` is from the global minimum, with a checkable certificate.

      .. card-footer::

         Tutorial :octicon:`arrow-right`


Citing
------

.. rst-class:: hc-lead

If you use humancompatible.train in your research, please cite the benchmark paper,
and the SPBM paper if you use ``PBM``:

.. code-block:: bibtex

   @inproceedings{kliachkin2026benchmarking,
     title     = {Benchmarking Stochastic Approximation Algorithms for
                  Fairness-Constrained Training of Deep Neural Networks},
     author    = {Kliachkin, Andrii and Lep{\v{s}}ov{\'a}, Jana and
                  Bareilles, Gilles and Mare{\v{c}}ek, Jakub},
     booktitle = {14th International Conference on Learning Representations},
     url       = {https://arxiv.org/abs/2507.04033},
     year      = {2026}
   }

   @article{bosak2026stochastic,
     title     = {Stochastic Penalty-Barrier Method for Constrained Machine Learning},
     author    = {Bos{\'a}k, Adam and Kliachkin, Andrii and Bareilles, Gilles and
                  Gehret, Allen and Shafiei, Allahkaram and Lep{\v{s}}ov{\'a}, Jana and
                  Mare{\v{c}}ek, Jakub},
     journal   = {arXiv preprint arXiv:2605.18618},
     url       = {https://arxiv.org/abs/2605.18618},
     year      = {2026}
   }


.. toctree::
   :hidden:

   Install <install>
   Tutorials <tutorials/index>
   API Reference <api_reference/index>
   Support <support>
