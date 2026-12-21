"""Raiden's datasets: raw recordings -> a LeRobot repo (``rd convert``), and back.

The released dataset is a LeRobot v3.0 repo with Raiden's extras (``meta/raiden/``); ``--format
v2.1`` writes the same content in LeRobot v2.1 (openpi / pi0.5). See docs/guide/conversion.md.

* :func:`~raiden.dataset.convert.convert` / :func:`~raiden.dataset.convert.find_recordings`:
  ``rd convert`` (:mod:`raiden.dataset.sources` reads the cameras, :mod:`raiden.dataset.frames`
  samples the robot log, :mod:`raiden.dataset.lerobot` writes the repo)
* :mod:`raiden.dataset.extras`: ``meta/raiden/`` and ``raiden/``
* :func:`~raiden.dataset.check.check_lerobot`: the check ``rd convert`` runs at the end
* :mod:`raiden.dataset.card`: the dataset card (``README.md``)
* :class:`~raiden.dataset.reader.Repo`: read a repo without lerobot (``rd visualize``, ``rd replay``)
* :mod:`raiden.dataset.depth`: depth from the stereo pairs

The video code needs PyAV (the ``dataset`` extra); importing this package does not.
"""

__all__ = ["Repo"]


def __getattr__(name):
    if name == "Repo":
        from raiden.dataset import reader

        return reader.Repo
    raise AttributeError(name)
