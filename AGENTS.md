# Fizgig

## Restart after code changes

Fizgig's web UI runs in Chris's user systemd session as `fizgig.service`. After changing Python or web UI code, restart the service so the running server loads the changes:

```bash
systemctl --user restart fizgig.service
systemctl --user status fizgig.service --no-pager
```

Do not use a bare `kill` or `pkill` for the normal restart. The unit is defined at `/home/chris/.config/systemd/user/fizgig.service`; it runs `/media/chris/data/fizgig/venv/bin/python fizgig.py --web` from `/media/chris/data/fizgig`. It uses `KillMode=control-group` and `TimeoutStopSec=60`, allowing the server to shut down any training child before the cgroup is killed.

The web port comes from `user_data/prefs.json` (`web_port`; currently `19081`). After restarting, verify that the page responds:

```bash
port=$(venv/bin/python -c 'import json; print(json.load(open("user_data/prefs.json")).get("web_port", 8081))')
curl -fsS -o /dev/null "http://127.0.0.1:${port}/"
```

If a training run is active, pause it and wait for its save before restarting when possible.
