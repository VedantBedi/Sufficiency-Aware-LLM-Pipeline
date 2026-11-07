"""Local dashboard. Run with the same Python environment as main.py."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
RUN_LOCK = threading.Lock()
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')


def pipeline_events(query):
    """Stream the real CLI's merged stdout/stderr, then its final answer."""
    command = [sys.executable, '-u', str(ROOT / 'main.py'), '--split', 'test', '--query', query]
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                               errors='replace', bufsize=1,
                               env={**os.environ, 'PYTHONUNBUFFERED': '1'})
    answer = []
    collecting = False
    try:
        for raw in process.stdout:
            line = ANSI.sub('', raw).rstrip('\r\n')
            yield {'type': 'log', 'text': line}
            if collecting:
                answer.append(line)
            elif line.strip() == 'Answer:':
                collecting = True
        code = process.wait()
        if code:
            yield {'type': 'error', 'text': f'Pipeline exited with code {code}. See the output above.'}
        elif not collecting or not '\n'.join(answer).strip():
            yield {'type': 'error', 'text': 'The pipeline finished without a final answer. See the output above.'}
        else:
            yield {'type': 'answer', 'text': '\n'.join(answer).strip()}
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ('/', '/index.html'):
            self.send_error(404)
            return
        page = (ROOT / 'dashboard/index.html').read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(page)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self):
        if self.path != '/api/run':
            self.send_error(404)
            return
        # Only requests from this local dashboard may launch the pipeline.
        allowed = {f'localhost:{self.server.server_port}', f'127.0.0.1:{self.server.server_port}'}
        host = self.headers.get('Host', '')
        origin = self.headers.get('Origin')
        if host not in allowed or (origin and origin != f'http://{host}'):
            self.send_error(403)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 65536 or self.headers.get_content_type() != 'application/json':
                raise ValueError
            data = json.loads(self.rfile.read(length))
            query = data.get('query') if isinstance(data, dict) else None
            if not isinstance(query, str) or not query.strip() or len(query) > 10000:
                raise ValueError
        except (ValueError, TypeError):
            self.send_error(400, 'Provide a nonempty query of at most 10000 characters.')
            return
        if not RUN_LOCK.acquire(blocking=False):
            self.send_error(409, 'A query is already running. Please wait for it to finish.')
            return
        events = None
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            events = pipeline_events(query.strip())
            for event in events:
                self.wfile.write((json.dumps(event) + '\n').encode('utf-8'))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            try:
                self.wfile.write((json.dumps({'type': 'error', 'text': str(error)}) + '\n').encode())
                self.wfile.flush()
            except OSError:
                pass
        finally:
            if events is not None:
                events.close()
            RUN_LOCK.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8501)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Dashboard: http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
