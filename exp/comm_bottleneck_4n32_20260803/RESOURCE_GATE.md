# 4n32 live resource gate

> Historical DL3DV032 resource snapshot only. It predates the H3DGS Campus 30k
> migration and must not be cited as a Campus preflight or experiment.

This file records availability only.  It is not a performance result and no
training arm was launched from this snapshot.

- Scan time: `2026-08-03T05:39:21.595027+00:00`
  (`2026-08-03 13:39:21 Asia/Shanghai`)
- Inventory: `/jizhicfs/pkuhetu/luolongzan/gpu-list.txt`
- Inventory SHA256:
  `72e57236b2b33fbe4f06a38544b44a57beb8de2c47c8143f33321f478cdf4e37`
- Contract: 3 samples, 2-second interval, expected 8 GPUs per host, checked
  rendezvous ports `30728,30729,30730,30731`.
- Outcome: `safe_gpu_count=16`, `reclaimable_gpu_count=8`; only two fully
  `AVAILABLE` hosts existed, short of the required four.

| Host | Status | Gate evidence |
|---|---|---|
| `28.49.52.148` | `UNREACHABLE` | SSH port 36000 refused |
| `28.49.199.219` | `UNREACHABLE` | SSH port 36000 refused |
| `28.49.39.244` | `AVAILABLE` | GPUs `0..7` safe; no listener on the four requested ports |
| `29.162.234.163` | `AVAILABLE` | GPUs `0..7` safe; no listener on the four requested ports |
| `28.59.80.224` | `RECLAIMABLE` | all 8 GPUs attached to old `nvitop` process group `1647876`; not safe without authorized targeted cleanup and a fresh scan |
| `28.59.87.74` | `BUSY` | 8 compute apps plus Ray/pending work; all GPUs dirty |
| `28.49.193.152` | `TIMEOUT` | SSH probe exceeded 20 seconds |
| `29.162.245.250` | `BUSY` | 2 compute apps and one GPU-attached process; all GPUs dirty |

No process was terminated.  The launcher requires four hosts with exact
`AVAILABLE` status and safe GPU indices `0..7`, so the full sequence was not
invoked.  A separate negative preflight smoke test with an unavailable host
returned nonzero without leaving an arm directory or scan temporary file.

A compact follow-up recheck at `2026-08-03T05:42:50.635394+00:00` found three
fully available hosts (`28.49.39.244`, `29.162.234.163`,
`29.162.245.250`), while `28.59.80.224` remained `RECLAIMABLE` and all other
inventory entries were busy or unreachable.  This still did not meet the
four-host launch gate.

The next compact recheck at `2026-08-03T05:52:55.689858+00:00` fell back to
two available hosts (`28.49.39.244`, `29.162.234.163`); `28.59.80.224` and
`29.162.245.250` were both `BUSY`.  Thus there was no longer even a four-node
set consisting of three available plus one reclaimable host.

A full follow-up scan at `2026-08-03T05:55:30.907969+00:00` again found only
the same two fully `AVAILABLE` hosts.  `28.59.80.224` returned to
`RECLAIMABLE` because process group `1647876` (`nvitop`) remained attached to
all eight GPUs, while `29.162.245.250` was `BUSY` with a newly started profiling
job.  The safe/reclaimable counts were therefore `16/8`; no cleanup or training
launch was performed.

At `2026-08-03T06:05:03.667311+00:00`, the compact full-inventory recheck still
reported only those two `AVAILABLE` hosts (`safe_gpu_count=16`).  Three hosts,
including `28.59.80.224`, timed out; `29.162.245.250` remained `BUSY`, and the
two previously unreachable hosts were unchanged.  Because a timeout is not
availability evidence, no arm was launched.

The `2026-08-03T06:13:28.153902+00:00` recheck was unambiguous but unchanged:
only `28.49.39.244` and `29.162.234.163` were `AVAILABLE`; all four reachable
alternatives were `BUSY`, and the other two hosts were `UNREACHABLE`
(`safe_gpu_count=16`, `reclaimable_gpu_count=0`).  The
`2026-08-03T06:20:14.006188+00:00` recheck had the same two available hosts;
one busy alternative timed out, which still cannot satisfy the gate.

At `2026-08-03T06:27:38.511736+00:00`, availability fell to one host:
`28.49.39.244` remained `AVAILABLE`, `29.162.234.163` became `BUSY`, all other
reachable hosts were also `BUSY`, and two hosts were still `UNREACHABLE`
(`safe_gpu_count=8`).

The `2026-08-03T06:35:42.436391+00:00` scan recovered two available hosts
(`28.49.39.244`, `29.162.245.250`) and classified all eight GPUs on
`29.162.234.163` as `RECLAIMABLE`; all other reachable hosts remained `BUSY`.
Even an authorized cleanup would therefore yield only three hosts, so no
cleanup was requested or performed (`safe_gpu_count=16`,
`reclaimable_gpu_count=8`).

At `2026-08-03T06:46:06.069162+00:00`, `29.162.245.250` was busy again.  The
inventory therefore contained one `AVAILABLE` host and one eight-GPU
`RECLAIMABLE` host (`safe_gpu_count=8`, `reclaimable_gpu_count=8`), still far
short of four launchable nodes.

The `2026-08-03T06:55:44.457074+00:00` scan briefly reported two available
hosts plus two reclaimable hosts.  A provenance-focused rescan only 33 seconds
later retained the two available hosts (`28.49.39.244`, `29.162.245.250`) but
only one reclaimable host (`28.59.87.74`), so even cleanup could not form four
nodes.  That remaining classification involved Ray/pending process group
`3456855` (PIDs `3456960,3456961,3457033,3457035`, approximately 2,983 seconds
old), not an unowned launcher artifact.  No signal or cleanup was sent.

After launcher hardening, paired real negative preflights completed at
`2026-08-03T07:02:18Z`:

- profile output: `negative_profile_gate_20260803_1500`, exit `1`;
- correctness output: `negative_correctness_gate_20260803_1500`, exit `1`.

Both arm directories contain only `launcher_logs/gpu_scan.json`; neither has a
contract, ready marker, start gate, node status, completion, SSH/torchrun
process, or GPU lease.  Their independent scans agreed on exactly two available
hosts (`28.59.87.74`, `28.49.193.152`; `safe_gpu_count=16`) and no reclaimable
host.  Thus the raw failure evidence was preserved without crossing the
training boundary.

The full-inventory audit at `2026-08-03T07:07:37.428574+00:00`
(`2026-08-03 15:07:37 Asia/Shanghai`) reproduced the same hard gate:
`28.59.87.74` and `28.49.193.152` were the only `AVAILABLE` hosts
(`safe_gpu_count=16`, `reclaimable_gpu_count=0`).  Hosts `28.49.52.148` and
`28.49.199.219` refused SSH on port 36000; `28.49.39.244`,
`29.162.234.163`, `28.59.80.224`, and `29.162.245.250` were all `BUSY` on
GPUs `0..7`.  No process was signaled and no training arm was launched.

Reproduction command:

```bash
/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python -P \
  /root/.codex/skills/find-available-gpus/scripts/scan_gpu_list.py \
  --gpu-list /jizhicfs/pkuhetu/luolongzan/gpu-list.txt \
  --expected-gpus 8 --samples 3 --sample-interval 2 \
  --ports 30728,30729,30730,30731 --json
```
