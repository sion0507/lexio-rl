"""`python -m lexio_rl.experiments ...`로 실행했을 때 들어오는 곳. 실제 내용은 cli.py에 있다."""

import sys

from .cli import main

sys.exit(main())
