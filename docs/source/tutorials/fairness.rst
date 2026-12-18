Fairness Constraints and Samplers
=================================

Fairness-constrained training is one of the most common uses of constrained machine
learning. The ``humancompatible.train.fairness`` subpackage provides ready-made
constraint functions and batch samplers for it.

Fairness constraints
--------------------

Four popular fairness formulations are implemented in
``humancompatible.train.fairness``:

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - Function
     - Equalizes across groups
     - Inputs
   * - :func:`~humancompatible.train.fairness.constraints.demographic_parity`
     - Positive rate :math:`P(\hat Y = 1 \mid q)`
     - Predicted probabilities, groups
   * - :func:`~humancompatible.train.fairness.constraints.equal_opportunity`
     - True-positive rate :math:`P(\hat Y = 1 \mid Y = 1, q)`
     - Predicted probabilities, groups, labels
   * - :func:`~humancompatible.train.fairness.constraints.fpr_parity`
     - False-positive rate :math:`P(\hat Y = 1 \mid Y = 0, q)`
     - Predicted probabilities, groups, labels
   * - :func:`~humancompatible.train.fairness.constraints.loss_parity`
     - Mean loss
     - Per-sample losses, groups

The API is inspired by `fairret <https://github.com/aida-ugent/fairret>`__. Group
membership is a one-hot tensor of shape ``(n, K)`` for :math:`K` groups. Predictions are
probabilities of the positive class; ``loss_parity`` takes per-sample losses instead,
for example from a criterion with ``reduction="none"``.

What the functions return
~~~~~~~~~~~~~~~~~~~~~~~~~

Each function computes a statistic :math:`\bar\psi_q` for every group
:math:`q \in \{1, \dots, K\}` (the batch mean of the predicted probability, of the predicted
probability over samples with label 1 or 0, or of the loss) and, in ``"overall"`` mode, the
same mean :math:`\bar\psi` over the whole batch. It returns a vector of gaps, shaped for a
dual optimizer with ``is_ineq=True``: a constraint is satisfied when its value is
:math:`\le 0`.

.. list-table::
   :header-rows: 1
   :widths: 36 38 26

   * - Arguments
     - Values
     - Number of values
   * - ``mode="pairwise"`` (default)
     - :math:`\bar\psi_q - \bar\psi_{q'}` for every ordered pair :math:`q \neq q'`
     - :math:`K(K-1)`
   * - ``mode="pairwise", absolute=True``
     - :math:`|\bar\psi_q - \bar\psi_{q'}|` for every pair :math:`q < q'`
     - :math:`K(K-1)/2`
   * - ``mode="overall"``
     - :math:`\bar\psi - \bar\psi_q` for every group
     - :math:`K`
   * - ``mode="overall", ratio=True``
     - :math:`1 - \bar\psi_q / \bar\psi` for every group
     - :math:`K`

- **Pairwise gaps** come with both signs, so bounding all of them by :math:`\varepsilon`
  bounds :math:`|\bar\psi_q - \bar\psi_{q'}|` while each constraint stays smooth. ``absolute=True``
  halves the number of constraints, but each one is nonsmooth at 0.
- **Overall mode is one-sided**: it penalizes only groups whose rate is below the
  batch rate. ``fpr_parity`` and ``loss_parity`` flip the sign (:math:`\bar\psi_q - \bar\psi`, or
  :math:`\bar\psi_q / \bar\psi - 1` with ``ratio=True``), since a lower false-positive rate or loss
  is better. For ``fpr_parity``, this treats false positives as the harm: no group's
  false-positive rate may exceed the batch rate by more than ``bound``. Add
  ``absolute=True`` for a two-sided constraint.
- **The ratio** is only available in overall mode. It is more comparable across
  datasets whose overall rate differs, but because it is non-linear, its mini-batch
  estimate is biased.
- **bound** (:math:`\varepsilon`) is subtracted from every gap, so ``bound=0.05``
  allows each gap to be at most 0.05.
- **Absent groups**: if a group has no samples in the batch (for ``equal_opportunity``
  and ``fpr_parity``, no samples with the relevant label), every gap involving it is 0,
  with no bound subtracted: no evidence, rather than a spurious violation or satisfaction.

Example
~~~~~~~

Train under demographic parity with three groups, allowing each positive-rate gap to
be at most 0.05:

.. code-block:: python

   from humancompatible.train.dual_optim import ALM
   from humancompatible.train.fairness import demographic_parity

   K = 3  # number of groups
   # one multiplier per pairwise gap
   dual = ALM(m=K * (K - 1), lr=0.01, is_ineq=True)

   for x, sens, y in loader:  # sens: one-hot, shape (n, K)
       optimizer.zero_grad()
       logit = model(x)
       loss = criterion(logit, y)
       gaps = demographic_parity(logit.sigmoid(), sens, bound=0.05)
       dual.update_forward(loss, gaps).backward()
       optimizer.step()

For ``loss_parity``, compute per-sample losses and average them for the objective:

.. code-block:: python

   import torch.nn.functional as F
   from humancompatible.train.fairness import loss_parity

   per_sample = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
   loss = per_sample.mean()
   gaps = loss_parity(per_sample, sens, mode="overall", bound=0.02)   # K values

Batch samplers
--------------

In a random mini-batch, small groups may have few samples or none, which makes their
constraint estimates noisy or zero. ``humancompatible.train.fairness.utils`` provides
two samplers that control the group composition of each batch. Both yield whole
batches, so pass them to a ``DataLoader`` as ``batch_sampler=``, not ``sampler=``.

BalancedBatchSampler
~~~~~~~~~~~~~~~~~~~~

:class:`~humancompatible.train.fairness.utils.BalancedBatchSampler` puts the same
number of samples from each group, ``batch_size // K``, in every batch. The batch size
must be divisible by :math:`K`, and every group needs at least that many samples.

- **By default the larger groups are undersampled**: the epoch ends when the smallest
  group runs out.
- **Groups in** ``extend_groups`` (or every group, with ``True``) **are oversampled**
  instead: their samples are reused evenly across batches, never twice in one batch.
  The epoch then ends when the smallest group that is not extended runs out; with
  ``extend_groups=True``, it lasts as long as the largest group allows.

.. code-block:: python

   from torch.utils.data import DataLoader
   from humancompatible.train.fairness.utils import BalancedBatchSampler

   sampler = BalancedBatchSampler(
       group_onehot=sens, batch_size=48, extend_groups=True
   )
   # with 3 groups, every batch holds 16 samples of each
   loader = DataLoader(dataset, batch_sampler=sampler)

Equal group sizes over-represent small groups relative to the data. To recover an
unbiased estimate of the population loss, weight each sample by its group's entry in
``sampler.group_weights``:

.. code-block:: python

   # per-sample weight, shape (n, 1)
   weight = (sens @ sampler.group_weights).unsqueeze(1)
   loss = F.binary_cross_entropy_with_logits(logit, y, weight=weight)

ProportionalBatchSampler
~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~humancompatible.train.fairness.utils.ProportionalBatchSampler` draws
stratified batches: each batch has approximately the dataset's group proportions, and
at least one sample of every group, so no group disappears from a batch. An epoch is
about ``len(dataset) // batch_size`` batches. Groups that run out are reshuffled, so
samples of small groups can repeat within an epoch.

.. code-block:: python

   from humancompatible.train.fairness.utils import ProportionalBatchSampler

   sampler = ProportionalBatchSampler(group_onehot=sens, batch_size=64)
   loader = DataLoader(dataset, batch_sampler=sampler)

Rounding makes each batch slightly misrepresent the group proportions;
``sampler.group_weights`` (close to 1) corrects for it in the same way as above.

See the :doc:`API reference <../api_reference/utils>` for all parameters.
