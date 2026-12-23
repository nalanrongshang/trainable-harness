"""Attach one bounded training window to a running B04 worker on Windows."""
import argparse
import ctypes
import json
import msvcrt
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / 'amd_run01'
EXTRA = ROOT / 'amd_replications01'
STATUS = ROOT / 'window8h.json'


def read_status(folder):
    status = folder / 'status.json'
    return json.loads(status.read_text(encoding='utf8')) if status.exists() else {}


def busy(folder):
    lock = folder / 'train.lock'
    if not lock.exists():
        return False
    with lock.open('r+b') as stream:
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return True
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    return False


def report(folder, window, state):
    record = dict(window, state=state, supervisor=os.getpid(), active_folder=folder.name,
                  checked=datetime.now().astimezone().isoformat(timespec='seconds'),
                  last_logged=read_status(folder), main_reports=len(list(MAIN.glob('54*.json'))),
                  replication_reports=len(list(EXTRA.glob('54*.json'))))
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2), encoding='utf8')
    temporary.replace(STATUS)


def stop_after_step(folder, window):
    marker = folder / 'STOP'
    try:
        with marker.open('x', encoding='utf8') as stream:
            stream.write(window['deadline'])
    except FileExistsError:
        return
    report(folder, window, 'saving')
    while busy(folder):
        time.sleep(2)
    if marker.exists() and marker.read_text(encoding='utf8') == window['deadline']:
        marker.rename(folder / ('STOP.window-' + str(os.getpid())))
    report(folder, window, 'window_ended')


def supervise(start, folder=MAIN):
    deadline = start + timedelta(hours=8)
    end = deadline.timestamp()
    window = dict(start=start.isoformat(), deadline=deadline.isoformat(), initial=read_status(folder))
    if not start.timestamp() <= time.time() < end or not busy(folder):
        raise RuntimeError('Expected a live worker during the training window')
    child = None
    while True:
        if (folder / 'STOP').exists() or (MAIN / 'STOP').exists():
            if folder == EXTRA and not (folder / 'STOP').exists():
                stop_after_step(folder, window)
            report(folder, window, 'manual_stop')
            return
        if time.time() >= end:
            stop_after_step(folder, window)
            return
        running = busy(folder) if child is None else child.poll() is None
        if not running:
            final = read_status(folder)
            expected = 9 if folder == MAIN else 15
            if not final.get('finished') or final.get('completed') != expected:
                report(folder, window, 'worker_exited_early')
                raise RuntimeError('Worker exited before completing queue')
            if folder == EXTRA or end - time.time() < 10:
                report(folder, window, 'complete')
                return
            folder = EXTRA
            if folder.exists():
                report(folder, window, 'replication_directory_exists')
                raise FileExistsError(folder)
            with (ROOT / 'replications01.log').open('ab') as log:
                child = subprocess.Popen([sys.executable, '-u', 'train_local.py', '--replicate'],
                                         cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
        report(folder, window, 'running')
        time.sleep(min(10, max(0, end - time.time())))


def main():
    global STATUS
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', required=True, type=datetime.fromisoformat)
    parser.add_argument('--replications-only', action='store_true')
    args = parser.parse_args()
    if args.replications_only:
        STATUS = ROOT / 'replication_window.json'
    if args.start.tzinfo is None:
        raise ValueError('Expected timezone offset')
    with (ROOT / 'window8h.lock').open('a+b') as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        keep_awake = ctypes.windll.kernel32.SetThreadExecutionState
        if not keep_awake(0x80000001):
            print('Idle sleep prevention unavailable', flush=True)
        try:
            supervise(args.start, EXTRA if args.replications_only else MAIN)
        finally:
            keep_awake(0x80000000)


if __name__ == '__main__':
    main()
