"""Online correction with two streams. Outline only, the interface will change.

The tracker updates the twin at its full rate. Vision runs slower and corrects it when
should_correct() allows. Corrections are reversible, so a wrong one can be taken back.
"""


def run_online(tracker_stream, image_stream, twin, settings):
    """Process both streams in time order and yield the corrected twin state."""
    raise NotImplementedError


def find_revisits(frame, keyframes):
    """Earlier keyframes that show the same place, proposed by appearance, checked by geometry."""
    raise NotImplementedError


def redo_removal(twin, corrected_drill_poses, start_s):
    """Undo bone removal from start_s on and apply it again with the corrected poses."""
    raise NotImplementedError
