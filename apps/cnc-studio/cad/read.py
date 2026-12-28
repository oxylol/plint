"""Run by server.js for /api/cad: read.py FILE NAME, the name as the user knows it; JSON on stdout."""
import json
import os
import resource
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    path, name = sys.argv[1], sys.argv[2]
    limit = int(os.environ.get('CAD_MEMORY_MB', '1400')) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    try:
        if name.lower().endswith('.dxf'):
            import dxf
            out = dxf.read(path, name)
        else:
            import fusion
            out = fusion.read(path, name)
    except MemoryError:
        out = {'error': 'the file is too large to read here'}
    except Exception as e:
        if os.environ.get('CAD_DEBUG'):
            raise
        print(f'{type(e).__name__}: {e}', file=sys.stderr)
        out = {'error': f'the file could not be read ({str(e)[:200] or type(e).__name__})'}
    except BaseException as e:  # buildf3d panics when it cannot get the memory
        if type(e).__name__ != 'PanicException':
            raise
        out = {'error': 'the file is too large to read here'}
    json.dump(out, sys.stdout, ensure_ascii=False, separators=(',', ':'))


main()
