# Backup and recovery (spec §12.4; D107)

Data lives in two places: **Neon** (Postgres) and **Cloudflare R2** (files). The code is on
GitHub. This is the third copy of the data, on the owner's Mac.

## Acceptance (stated 2026-12-07, before the first run)

1. **Database:** a dump restored into an empty Postgres matches Neon's snapshot: the same
   rows and the same SHA-256 for every table, with foreign keys enforced.
2. **Files:** every file in scope is on the Mac and matches R2's checksum.
3. **No side effects:** Neon and R2 are only read. A restore refuses a database with any table.

## What is copied

`uv run adatta backup` writes to `BACKUP_DIR` (default `~/adatta-backups`, outside the repo
so that `git clean` can't reach it; readable by the owner only).

| Where | What |
|---|---|
| `database/<stamp>/` | Every table, from one consistent snapshot; `manifest.json` has the migration and each table's rows and SHA-256. The newest 8 are kept |
| `files/` | The R2 bucket, except large results that a rerun rebuilds (`SKIP` in `adatta/backup.py`: backtests, training tables, dev reports). New kinds of file are copied by default |
| `files-replaced/<stamp>/` | The earlier version of a file that changed in R2 |
| `last.json` | The last run's counts |

A file deleted in R2 stays in `files/`. **Not copied:** `.env` and the GitHub secrets (keep
those in a password manager; done, owner, 2026-12-14).

## If Neon is lost or damaged

1. **A recent mistake:** use Neon's own rewind first (Console, Restore). It reaches back as
   far as the project's history window (Settings, Postgres; 7 days, set by the owner on
   2026-12-14), and loses the least.
2. **Otherwise, from the backup:**
   - Stop capture: disable the `capture`, `serve` and `national_serve` workflows on GitHub.
   - Create an **empty** Neon database and set `RESTORE_DATABASE_URL` to its connection string
     (`postgresql+psycopg://...`) in the shell. Never put it on the command line.
   - `uv run adatta backup-restore ~/adatta-backups/database/<stamp> --allow-remote`
   - It must print `'differ': []`.
   - Put the new string in `.env` and in the `DATABASE_URL` GitHub secret, then re-enable the
     workflows.
3. **The gap since the backup:** results, lineups and odds payloads captured since are in R2.
   Forecasts made since are lost. Never recreate them: a forecast counts in a live test only
   if it was stored before kickoff.

## If R2 is lost

1. Create a bucket and its keys; update `.env` and the GitHub secrets.
2. Upload `files/` to it, keeping the paths (any S3 tool).
3. Skipped results come back by rerunning their workflow, if they are needed. **Never re-open
   a holdout:** its markers (`backtest/holdout/`) are in the backup.

## Proving it works

`uv run adatta backup-test` (needs Docker running) checks every file against R2 and restores
the newest dump into a throwaway Postgres that is removed afterwards. Run it after a migration
and every few months.

## Result (2026-12-07): all three checks pass

- **First backup** (12 min 37 s): 40 tables, 2,728,934 rows (69 MB compressed); 75,118 files
  (1.2 GB).
- **1, database:** restored into Postgres 16 from the migrations up; 0 of 40 tables differ.
- **2, files:** 0 missing, 0 wrong. 5 were written to R2 after the backup began, counted apart.
- **3, no side effects:** reads only, in a read-only transaction; the throwaway database was
  removed.
- **Weekly:** a launchd job on the Mac (`com.adatta.backup`). Run once by hand through launchd:
  exit 0, 7 new files copied. If the Mac is asleep at the time, it runs on waking. A failure
  shows a notification; the log is `~/adatta-backups/backup.log`.
