"""Run by server.js for /api/cad: a CAD file on stdin, its name as the argument, JSON on stdout."""
import json
import os
import resource
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    name = sys.argv[1]
    limit = int(os.environ.get('CAD_MEMORY_MB', '1400')) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    data = sys.stdin.buffer.read()
    try:
        if name.lower().endswith('.dxf'):
            import dxf
            out = dxf.read(data, name)
        else:
            import fusion
            out = fusion.read(data, name)
    except MemoryError:
        out = {'error': 'the file is too large to read here'}
    except Exception as e:
        if os.environ.get('CAD_DEBUG'):
            raise
        print(f'{type(e).__name__}: {e}', file=sys.stderr)
        out = {'error': f'the file could not be read ({str(e)[:200] or type(e).__name__})'}
    json.dump(out, sys.stdout, ensure_ascii=False, separators=(',', ':'))


main()
