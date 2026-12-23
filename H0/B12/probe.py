"""Run only the bundled B11 suite. Capture call edges on the clean revision."""
import json
import sys
import unittest

from test_control import Tests


def run():
    edges = set()
    results = {}
    for name in unittest.defaultTestLoader.getTestCaseNames(Tests):
        def capture(frame,event,arg):
            if event!='call' or frame.f_globals.get('__name__') not in ('control','files','problems'):
                return
            child = frame.f_globals['__name__']+'.'+frame.f_code.co_qualname
            parent = frame.f_back
            while parent and parent.f_globals.get('__name__') not in ('control','files','problems','test_control'):
                parent = parent.f_back
            source = name if not parent or parent.f_globals['__name__']=='test_control' else (
                parent.f_globals['__name__']+'.'+parent.f_code.co_qualname)
            if source!=child:
                edges.add((source,child))
        result = unittest.TestResult()
        try:
            if '--trace' in sys.argv:
                sys.setprofile(capture)
            Tests(name).run(result)
        finally:
            sys.setprofile(None)
        if result.testsRun!=1 or result.skipped:
            raise RuntimeError(name)
        results[name] = result.wasSuccessful()
    print(json.dumps(dict(edges=sorted(edges),tests=results)))


if __name__=='__main__':
    run()
