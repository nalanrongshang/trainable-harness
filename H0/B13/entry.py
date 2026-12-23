"""Single-file entry point for the portable demonstration and source bundler."""
import sys

from bundle import main
from demo import demo

if len(sys.argv)==1:
    demo()
else:
    raise SystemExit(main())
