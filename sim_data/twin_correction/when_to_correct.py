"""Rule for when the twin should be corrected.

Correcting costs accuracy when the tracker is already right or the cloud is misaligned
(experiments/correction_loop/ALIGNMENT.md, section 2), so a correction has to be earned.
"""


def should_correct(gap_m, uncertainty_m, confidence=1.0, expected_drift_m=None, critical_m=None):
    """True if the measured gap should be applied to the twin.

    gap_m             size of the correction found by the cavity alignment
    uncertainty_m     from align_undrilled(). A gap within it is not evidence of drill error
    confidence        0 to 1, how much of the cavity was seen and matched
    expected_drift_m  how far the tracker is expected to have drifted since the last correction
    critical_m        distance from the burr to the nearest critical structure

    The last two are optional. The rule must work without them.
    """
    raise NotImplementedError
