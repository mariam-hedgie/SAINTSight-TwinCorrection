#!/usr/bin/env python3
"""Stop both rosbag2 processes cleanly on Ctrl+C or if either recorder exits early."""

import os
import shlex
import signal
import subprocess
import sys
import time


def main(commands):
    jobs = []
    try:
        for command in commands:
            jobs.append(subprocess.Popen(shlex.split(command), start_new_session=True))
        while all(job.poll() is None for job in jobs):
            time.sleep(0.2)
        raise SystemExit("Recorder exited early. Check both bags.")
    except KeyboardInterrupt:
        print("Closing the main and CameraInfo bags")
    finally:
        for job in jobs:
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGINT)
        for job in jobs:
            job.wait()


if __name__ == "__main__":
    main(sys.argv[1:])
