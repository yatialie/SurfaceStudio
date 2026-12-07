import sys
from pathlib import Path

if __name__ == "__main__":
    if getattr(sys,"frozen",False) and Path(sys.executable).stem.lower()=="surf":
        from surface.__main__ import main
    else:
        from surface.studio import main
    raise SystemExit(main())
