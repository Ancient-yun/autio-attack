"""Client-side experiment paths. Local overrides are never part of a run bundle."""
import getpass
import json
import os
import re
from pathlib import Path

_config = Path(__file__).with_name('.local-paths.json')
_settings = json.loads(_config.read_text(encoding='utf-8-sig')) if _config.is_file() else {}
RESULTS = Path(os.getenv('MUTE_RESULTS_ROOT') or _settings.get('results_root')
               or Path.home() / 'MUTE-results' / 'TH1KH-86-20261214').expanduser().resolve()
FLOW = RESULTS / 'flow-bridge-v1'
_user = os.getenv('MUTE_REMOTE_USER') or _settings.get('remote_user') or getpass.getuser()
if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*', _user):
    raise ValueError('Set MUTE_REMOTE_USER to a valid cluster username')
RUNS = f'/scratch/{_user}/mute/runs'
ARCHIVES = f'/appsdata/{_user}/mute/results'
