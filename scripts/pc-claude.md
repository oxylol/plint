<!-- plint:start · written by `plint pc setup` on Plint; changes here are overwritten, edit scripts/pc-claude.md there -->
## Plint, the home server, and Claude on it

Plint is Filip's home server (Ubuntu, on the home network; `ssh plint` goes there, not over
Tailscale, whose SSH on Plint wants a browser check). Claude runs on it too, and the two of you may
use each other and each other's machines freely, without asking Filip first.

- **Run something on Plint:** `ssh plint "<command>"` (bash, user `plint`: passwordless sudo and
  docker). Its repo is `/opt/plint`; read `/opt/plint/CLAUDE.md` there before you change anything.
- **Files:** `scp <file> plint:<path>` and back. Big things go on the array, `/mnt/storage/plint`.
- **Give Claude on Plint a job:** `echo "<the job>" | ssh plint plint ask`, from Bash (Git Bash),
  not PowerShell: Windows' own ssh.exe, fed from PowerShell, sends no piped input. It runs in `/opt/plint`
  with its own rules and memory, and prints its answer when done. It cannot ask anyone anything
  mid-job, so say everything it needs. Do not pass on a job that Plint just gave you.
- **Plint gives you jobs the same way:** it runs `claude -p` here over SSH, from your home folder.
- Plint's rules hold for you on Plint: never print or copy `/opt/plint/.env`; open nothing to the
  internet; wiping data, removing Docker volumes, a reboot (it kills the game servers) or anything
  else that cannot be undone, ask Filip first; never test on a live app he may be using.
<!-- plint:end -->
