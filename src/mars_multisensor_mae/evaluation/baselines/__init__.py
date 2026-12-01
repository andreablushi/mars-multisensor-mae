"""The models the evaluation scores in place of a trained run, by `--baseline` name."""

from mars_multisensor_mae.evaluation.baselines.momo import MOMOBaseline
from mars_multisensor_mae.evaluation.baselines.random import RandomBaseline

BASELINES = {one.name: one for one in (RandomBaseline, MOMOBaseline)}
