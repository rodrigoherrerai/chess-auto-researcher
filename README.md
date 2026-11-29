# Chess Zero Researcher

An unattended research run in which AI agents build a chess engine from nothing but the
rules of chess. They write the engine, the neural network and the training pipeline
themselves, train it by self-play on a rented GPU machine, and measure it against
Stockfish. No human games, opening books, existing engine code or pretrained weights.

You supply two API keys and a budget. The harness in this repo does the rest: it
schedules the agents, caps spending, keeps training alive, enforces the no-outside-data
rules, measures Elo, saves everything to your repo, and shows it all on a dashboard.

In the first run of this harness the agents' engine reached about 2586 Elo against
limited-strength Stockfish in under 22 hours, for about $65 of compute and tokens. The
engine, weights and research journal from that run are in
[`examples/first-run`](examples/first-run).

## How it works

```
You ── dashboard, phone alerts ──┐
                                 │
        ┌───────── RunPod pod (rented GPU machine) ─────────┐
        │  Harness (this repo, runs as root)                │
        │    wakes agents every 3 h · caps spend            │
        │    restarts training · measures Elo · saves       │
        │        │                         │                │
        │        ▼                         ▼                │
        │  Research agents ── code ──▶  Training            │──▶ GitHub (your repo)
        │  (Claude, restricted user)    (self-play, 24/7)   │    code, journal, weights
        └────────│──────────────────────────────────────────┘
                 ▼
          Anthropic API
```

- **Training runs continuously** and uses no tokens. It is whatever pipeline the agents
  wrote, kept alive by the harness.
- **Agents work in short bursts.** Every three hours a lead agent wakes, reads its own
  journal, checks results, changes the code, and stops. It can call specialist
  sub-agents (engineer, profiler, scout, reviewer, analyst) in parallel.
- **The harness is ordinary Python**, standard library only, and keeps working when
  token credit runs out.

## What you need

- A [RunPod](https://www.runpod.io) account with credit, and an API key.
- An [Anthropic API](https://console.anthropic.com) key with credit.
- A GitHub account.
- Python 3.9 or newer on your own computer, only to run the launcher.

Budget guide for the default machine (2x RTX 4090, about $1.80 per hour at the time of
writing): roughly $45 per day for the pod, and typically $20 to $75 per day in tokens,
capped by `config.json`.

## Quick start

1. **Make your own private copy of this repo.** Use GitHub's "Use this template" button
   (or fork it). The run commits its state to that repo every 10 minutes, so it must be
   yours, and it should stay private while a run is active.

2. **Create a GitHub token for the pod.** Fine-grained token, access to only that repo,
   permission "Contents: Read and write".

3. **Launch.** On your computer:

   ```bash
   git clone https://github.com/YOUR-NAME/YOUR-REPO && cd YOUR-REPO
   ```

   ```bash
   export RUNPOD_API_KEY=...  ANTHROPIC_API_KEY=...  GITHUB_TOKEN=...
   ```

   ```bash
   python3 scripts/launch.py --repo YOUR-NAME/YOUR-REPO --token-credit 500 --gpu-credit 500
   ```

   The launcher shows the hourly price and asks before creating anything. It stores the
   two keys as RunPod secrets, creates a storage volume and the pod, and prints your
   dashboard link and alert topic. `--token-credit` and `--gpu-credit` are the prepaid
   balances you loaded; they are only used for low-balance alerts.

4. **Watch.** Open the dashboard link. Install the [ntfy](https://ntfy.sh) app and
   subscribe to the printed topic to get alerts on your phone.

5. **Stop.** After `run_days` the run packages its results, stops training and tries to stop
   the pod; you get an alert telling you whether the pod is still billing. To end it early:

   ```bash
   python3 scripts/launch.py --terminate POD_ID --delete-volume VOLUME_ID
   ```

   The storage volume bills until it is deleted.

> The launcher follows RunPod's published REST API and is tested against a mock of it,
> but has not yet been exercised against the live API. If it fails, use the manual steps.

### Manual launch (RunPod console)

1. Secrets: create `chess_zero_anthropic_api_key` and `chess_zero_github_token`.
2. Storage: create a network volume (150 GB) in a data centre that has your GPU in stock.
3. Deploy a Secure Cloud GPU pod in the same data centre with:
   - image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, container disk 60 GB
   - the volume mounted at `/workspace`, HTTP port `8080` exposed
   - environment variables: `ANTHROPIC_API_KEY={{ RUNPOD_SECRET_chess_zero_anthropic_api_key }}`,
     `GITHUB_TOKEN={{ RUNPOD_SECRET_chess_zero_github_token }}`, `DASH_KEY` (a long random
     string), `NTFY_TOPIC` (a long random string), `CZ_GPU_USD_PER_HOUR` (the pod's price)
   - container start command (replace the repo):

     ```
     bash -c "( until [ -d /opt/chess-zero/.git ]; do git -c credential.helper='!f() { echo username=x-access-token; echo \"password=$GITHUB_TOKEN\"; }; f' clone -q https://github.com/YOUR-NAME/YOUR-REPO /opt/chess-zero || { rm -rf /opt/chess-zero; sleep 20; }; done; bash /opt/chess-zero/scripts/boot.sh ) >/var/log/chess-zero-start.log 2>&1 & exec /start.sh"
     ```
4. Dashboard: `https://<pod-id>-8080.proxy.runpod.net/?key=<DASH_KEY>`.

## The dashboard

Served by the pod on port 8080, protected by the key in the link.

![Dashboard during the first run: Elo curve, self-play volume and budget](docs/dashboard.png)

- **Elo curve** against Stockfish, with error margins.
- **Self-play volume** and what the agents say they are doing.
- **Budget:** token and GPU credit used, days of runway, spend per day.
- **Integrity:** which protections are enforced on this machine, and any violations.
- **Machine:** disk, memory, CPU and each GPU.
- **Saving:** when the last push to GitHub succeeded.
- **Journal, alerts and a log of agent wakes.**

When you add credit, record it on the dashboard so the low-balance alerts stay correct.

## Settings (`config.json`)

| Key | Default | Meaning |
|---|---|---|
| `run_days` | 14 | Length of the run |
| `wake_interval_min` | 180 | How often the lead agent wakes |
| `lead_model` | `claude-opus-5-5` | Model for the lead agent. Sub-agent models are set in `.claude/agents/`. |
| `token_cap_usd` | 1000 | Hard cap on tokens for the run |
| `daily_token_cap_usd` | 75 | Agents sleep until UTC midnight when reached |
| `per_wake_cap_usd` | 12 | Hard cap on a single wake |
| `sync_interval_min` | 10 | How often the run is pushed to GitHub |
| `require_isolation` | true | Refuse to start agents unless they can be confined |

The launcher sets machine-specific values (GPU price, credit balances, storage size)
as `CZ_*` environment variables on the pod, which override `config.json`.

## The rules, and how they are enforced

The agents may use published algorithm ideas they already know. They may not use
outside data, code or network access, and all evaluation must be learned from self-play.

| Protection | Mechanism |
|---|---|
| Agents cannot change the harness, budgets or rules | They run as an unprivileged user; those files are root-owned |
| No web access or downloads | Web tools are disabled; a hook blocks download, install and network commands |
| Agents cannot use Stockfish | The binary is readable by root only. Agents can only request a measurement. |
| The Elo curve cannot be faked | Only the harness-run referee writes it |
| Credentials stay private | Agent processes see only the Anthropic key; pushes are scanned for keys |
| Everything is recorded | Every agent tool call is logged where agents cannot edit it |
| Outside connections are noticed | Connections by agent processes to unknown hosts raise an alert |

Limits you should know about:

- **The agents already know chess programming.** They have read the literature, so the
  search techniques and network design they pick are standard published ones. The claim
  this supports is "no chess data and no existing engine code", not "invented from nothing".
- **Training cannot be fully cut off from the network on RunPod.** Outside connections
  are detected by sampling every few seconds, not prevented.
- **The Elo number is an estimate.** It is measured at 100 ms per move against Stockfish's
  strength-limited mode, which is calibrated for slower games, so it likely reads high
  compared with a standard rating list.

## Repository layout

| Path | What it is |
|---|---|
| `AGENT.md` | The agents' charter: rules, file contracts, measurement protocol |
| `.claude/agents/` | The specialist sub-agents |
| `harness/supervisor.py` | The main loop: wakes, budgets, monitoring, saving |
| `harness/isolation.py`, `harness/guard.py` | Confinement of the agents and the command guard |
| `harness/measure.py` | The Stockfish referee |
| `harness/dashboard.py`, `harness/dashboard.html` | The dashboard |
| `scripts/launch.py` | One-command launch and teardown |
| `scripts/boot.sh`, `setup.sh`, `start.sh`, `sync.sh` | Run on the pod |
| `examples/first-run/` | Engine, weights and journal from the first run |

During a run the agents add `engine/`, `train/`, `run/` and `artifacts/`, and the harness
adds `state/` and `audit/`. To start a fresh run in the same repo, delete those first.

## Before making a repo with a run in it public

The sync script refuses to commit anything that looks like a credential, but review
`state/`, `audit/` and the agents' files yourself first, and turn on GitHub's secret
scanning and push protection.

## Licence

MIT. See [LICENSE](LICENSE). Stockfish and the python-chess library are installed on the
pod at run time for measurement only and are not part of this repository.
