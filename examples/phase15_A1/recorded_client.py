"""Record every actual isolated Codex attempt; freeze the first valid response."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

from jsonschema import Draft202012Validator, ValidationError

from scoop._io import read, sha, write
from scoop.language.client import CodexClient, request_key


def utc():
    return datetime.now(timezone.utc).isoformat()


class RecordedClient:
    """A JSONClient decorator, using the unchanged SCOOP CodexClient adapter."""

    def __init__(self, folder, *, timeout=120.):
        self.folder = Path(folder)
        self.timeout = timeout
        self.last_metadata = {}

    def complete_json(self, prompt, schema, *, tag=""):
        folder = self.folder
        folder.mkdir(parents=True, exist_ok=True)
        key = request_key(prompt, schema)
        request = dict(request_sha256=key, prompt=prompt, schema=schema, tag=tag)
        if (folder/'request.json').exists():
            assert read(folder/'request.json') == request, 'Frozen language request changed'
        else:
            write(folder/'request.json', request)
        frozen = folder/'frozen.json'
        if frozen.exists():
            result = read(frozen)
            assert result['request_sha256'] == key
            self.last_metadata = dict(result.get('metadata', {}), cached=True)
            if result['status'] != 'AVAILABLE':
                raise RuntimeError('Frozen unavailable language response: '+result['status'])
            Draft202012Validator(schema).validate(result['answer'])
            return result['answer']
        # Resuming an unfinished logical request cannot silently re-ask it.
        if list(folder.glob('attempt_*.json')):
            raise RuntimeError('Incomplete prior language attempt requires an explicit technical-failure audit')
        client = CodexClient(timeout=self.timeout, cache_dir=folder/'adapter_cache')
        original_run = subprocess.run
        attempts = []

        def run(argv, **kwargs):
            if 'exec' not in argv:
                return original_run(argv, **kwargs)
            if len(attempts) >= 3:
                raise RuntimeError('Three actual attempts exhausted')
            index = len(attempts)+1
            cwd = Path(kwargs['cwd'])
            assert not list(cwd.iterdir()), 'Language workspace must start empty'
            assert '--ignore-user-config' in argv and '--ephemeral' in argv
            assert kwargs.get('input') == prompt
            schema_path = Path(argv[argv.index('--output-schema')+1])
            output_path = Path(argv[argv.index('-o')+1])
            row = dict(index=index, started_utc=utc(), request_sha256=key,
                       empty_workspace=True, schema_sha256=sha(schema_path),
                       argv=argv, status='STARTED')
            attempts.append(row)
            write(folder/f'attempt_{index:02d}.json', row)
            tick = time.monotonic()
            try:
                result = original_run(argv, **kwargs)
                row.update(returncode=result.returncode, status='RETURNED')
                # Retain event kinds and usage only, never reasoning text.
                kinds = set(); usage = []
                for line in result.stdout.splitlines():
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    kinds.add(str(event.get('type')))
                    if event.get('item', {}).get('type'):
                        kinds.add('item:'+event['item']['type'])
                    if event.get('usage') is not None:
                        usage.append(event['usage'])
                row.update(event_kinds=sorted(kinds), usage=usage,
                           stdout_sha256=hashlib.sha256(result.stdout.encode()).hexdigest(),
                           stderr_sha256=hashlib.sha256(result.stderr.encode()).hexdigest())
                if output_path.is_file():
                    try:
                        answer = json.loads(output_path.read_text('utf-8'))
                        Draft202012Validator(schema).validate(answer)
                        row.update(structured_status='SCHEMA_VALID', answer=answer)
                    except (json.JSONDecodeError, ValidationError):
                        row['structured_status'] = 'INVALID_JSON_OR_SCHEMA'
                else:
                    row['structured_status'] = 'MISSING_STRUCTURED_JSON'
                return result
            except subprocess.TimeoutExpired:
                row['status'] = 'TIMEOUT'
                raise
            except Exception as error:
                row.update(status='TECHNICAL_EXCEPTION', exception_type=type(error).__name__)
                raise
            finally:
                row.update(finished_utc=utc(), elapsed_s=time.monotonic()-tick)
                write(folder/f'attempt_{index:02d}.json', row)

        error = None
        subprocess.run = run
        try:
            while len(attempts) < 3:
                try:
                    answer = client.complete_json(prompt, schema, tag=tag)
                    self.last_metadata = dict(client.last_metadata, actual_attempts=len(attempts))
                    write(frozen, dict(status='AVAILABLE', request_sha256=key,
                                       frozen_utc=utc(), answer=answer, metadata=self.last_metadata,
                                       attempts=attempts, semantic_retry=False))
                    return answer
                except (subprocess.TimeoutExpired, json.JSONDecodeError, ValidationError) as exc:
                    error = exc
                except RuntimeError as exc:
                    error = exc
                    # Nonzero process exits, isolation errors and semantic answers
                    # never trigger another request. Only missing JSON may retry.
                    if 'without its structured output file' not in str(exc):
                        break
                if len(attempts) >= 3:
                    break
        finally:
            subprocess.run = original_run
        self.last_metadata = dict(client.last_metadata, actual_attempts=len(attempts))
        write(frozen, dict(status='UNAVAILABLE', request_sha256=key, frozen_utc=utc(),
                           error_type=type(error).__name__, error=str(error),
                           metadata=self.last_metadata, attempts=attempts, semantic_retry=False))
        raise RuntimeError('Frozen language request unavailable') from error
