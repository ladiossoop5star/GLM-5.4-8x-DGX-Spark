# Install and operate the cluster

## 1. Prepare the hosts

Use eight dedicated ARM64 DGX Spark GB10 hosts. Rank 0 runs the controller. A rank of your choice stores the only complete weight set. Reserve the deployment account, ports, GPU and cache paths for this instance.

| Requirement | Check on each machine |
| --- | --- |
| Runtime | Linux ARM64, Python 3.10+, working NVIDIA driver, Docker Engine and NVIDIA Container Toolkit. The deployment account can run Docker. |
| Tools | Git, Bash, GNU patch, util-linux, iproute2, zstd, OpenSSH and NFS client tools. Docker BuildKit on the head. |
| Storage host | NFS kernel server already running, Python requests available to `python3 -I`. The head and storage host need outbound HTTPS for the downloads. |
| Memory | At least 100 GiB MemAvailable and no compute processes when starting. |
| Storage | Local NVMe data path on every host. Plan for about 407 GB of model files on the storage host, Docker layers everywhere, a temporary compressed image archive on the head, compile caches, up to 100 GiB of disk KV per rank and 64 GiB free space per rank. |
| Fabric | Two active RoCEv2 ports with corresponding Ethernet interfaces. Port 1 on each HCA must expose a valid RoCEv2 GID at the chosen local index. |

Validate MTU, GID addresses, PFC/ECN policy and connectivity before launch. The scripts leave host network configuration unchanged.

Choose a dedicated, empty, local data directory. For the example path run this on **each host** as the intended deployment account. Check the path first. It must belong to the account and allow directory traversal for read-only NFS access.

```bash
test ! -e /srv/glm54-eight && sudo install -d -m 0711 -o "$(id -un)" -g "$(id -gn)" /srv/glm54-eight
nvidia-smi
ip -br address
for port in /sys/class/infiniband/*/ports/1; do
  echo "$port"
  grep -H . "$port"/gid_attrs/{ndevs,types}/* 2>/dev/null
done
```

Use a trusted, isolated fabric. Restrict NFS, SSH, distributed runtime and RDMA access to the eight hosts. Configure authenticated SSH from rank 0 with verified host keys and non-interactive access to each worker. The SSH name must match the machine's short hostname. SSH config may select the management address or login username.

## 2. Set the inventory

Copy [the example](../config/cluster.example.json) to `config/cluster.json`. The example uses documentation-only addresses. Replace every entry. Rank order follows the JSON array, starting at zero.

* `host` is the short hostname and `ip` belongs to the first fabric interface.
* `storage_rank` is an integer from 0 through 7. All servers use the same absolute `data_dir`.
* `bind_address` defaults to `127.0.0.1`. Use the head fabric IP only behind an appropriate access boundary. The API has no built-in authentication in this recipe. Keep the API and distributed master ports distinct.
* Do not edit the inventory or replace code during a run. Keep the controller's private `.local/` directory across restarts. Its run record scopes stop operations to the containers created by that deployment.

### Map the two rails

The cluster-wide `fabric` object in `config/cluster.json` supplies the defaults. Each node can override any of its fields. This example shows a single element of the eight-element `nodes` array on a host with different device names.

```json
{
  "host": "gb10-02",
  "ip": "192.0.2.12",
  "fabric": {
    "netdevs": ["eth8", "eth9"],
    "hcas": ["mlx5_2", "mlx5_3"],
    "gid_index": 5
  }
}
```

Pair the first netdev with the first HCA and the second netdev with the second HCA. Keep the physical rail order consistent across the cluster. Rail A carries traffic to four peers of opposite rank parity. Rail B handles the other three peers. The IP must belong to rail A. Each rank uses **one GID index for both rails**, shared by NCCL and the one-shot transport. Indices may differ between hosts. Inventories without a fabric section retain the original example settings.

Changing interface names or the GID only requires a new launch with the updated inventory once all ranks have the configurable transport image. Older images use a different native interface and do not accept the new parameters.

### Check all ranks before installing

```bash
./glm54 plan
./glm54 doctor
./glm54 doctor --json
```

`plan` prints the eight commands locally. `doctor` probes rank 0 locally and the other seven over SSH. It can run before `init`, without a built image or model. It does not create directories, request sudo, alter mounts, start containers, allocate GPU memory or send inference requests. Use `--inventory PATH` with either command to inspect another inventory. Run the doctor from its head host.

| Result | Interpretation |
| --- | --- |
| OK | The inspected prerequisites passed. No distributed collective or model ran. |
| WARN | Host in use, memory under the fresh-start threshold, missing data directory, MTU differences, limited disk cache space or another condition needing review. |
| FAIL | A blocking issue such as failed SSH, missing GB10, incorrect IP, disconnected device, incorrect GID mapping or insufficient NVMe space. |

Exit status 0 means no blocking errors, 1 means at least one rank failed, and 2 indicates invalid arguments or inventory. The JSON report contains rank numbers, diagnostic messages, memory and disk figures, and per-rail MTU. The storage estimate counts missing weight files by size. It does not verify their contents or include future Docker layers. A full new disk KV pool needs up to 100 GiB above the 64 GiB reserve. For example, 95 GiB free leaves at most 31 GiB for new blocks. Existing cache files may already occupy part of that budget.

Run `./glm54 init` after preparing all hosts to check identity and create local directories. Each container shares its host network and IPC namespaces.

## 3. Build and distribute

```bash
./scripts/build.sh
./glm54 distribute
```

The head retrieves pinned sources, verifies hashes, extracts the necessary stock Python files from a stopped Day-0 container, applies the patches, compiles the verbs library and SM121a Marlin projection with the pinned CUDA toolchain, and checks the resulting image without GPU access. Rebuild and distribute the full image to all eight ranks when upgrading. The projection loads `/opt/libstripe54.so` from the new image. Only the generated directory `.build/context` enters Docker. The image tag is `glm54-eight:fp8`. Distribution streams a compressed Docker archive over SSH to two workers at a time, then compares all root filesystem layers. The operation updates that dedicated tag. A failed transfer can leave `.local/image.tar.zst` on the head.

## 4. Download and mount one copy

Read the [model terms](sources.md) first. If authentication is required, store the read-only HF credential **only on the storage rank** as `~/.hf_token` with mode 0600. The downloader reads it locally. Docker and the remote ranks never receive the credential.

```bash
./glm54 weights
./glm54 mount
./glm54 check
```

The downloader resumes partial files and checks 292 files including 282 safetensors shards. It refuses to replace an existing file that fails verification. For a failed download, inspect space and access, then repeat the weights command.

Mount setup runs `sudo -n exportfs` on the server for each peer IP and `sudo -n mount` on the seven clients. Arrange permissions for the specific commands before use. The export is read-only with all users squashed. Clients mount NFS 4.2 with TCP, eight connections, hard mounts and nosuid/nodev/noexec. The server runs the model on the local files. Mounts and export rules are runtime state. Repeat `./glm54 mount` after a reboot. The controller never edits system-wide export files or unmounts an existing filesystem.

## 5. Serve

| Command | Action |
| --- | --- |
| `./glm54 check` | Verify image contents, free memory, GPU availability, ports, RoCE, local NVMe and read-only weight mounts |
| `./glm54 start` | Launch all eight ranks, detach the supervisor, wait up to two hours for API readiness |
| `./glm54 status` | Print rank state and MemAvailable |
| `./glm54 health` | Require eight matching running containers, fresh telemetry, HTTP health and the expected model ID |
| `./glm54 stop` | Request shutdown and remove only containers owned by this run |
| `./glm54 restart` | Stop, recheck prerequisites, launch again |

Drain traffic before stopping. Stop and restart interrupt active requests. Inspect `.local/watch.log` and `docker logs glm54-eight-r0` for startup errors. Collect container logs before stopping if needed. The supervisor runs under the deployment account, so keep its login session or service manager alive. No automatic boot service is installed.

### Watchdog and recovery

The supervisor samples all eight ranks about every three seconds. It requests shutdown on an OOM counter increase, less than 5 GiB available, or two consecutive readings under 7 GiB. Two readings under 10 GiB with more than 48 MiB of swap I/O per interval also trigger shutdown. A rank exit, failed monitoring stream or more than 21 seconds without telemetry triggers a stop attempt. A network partition can prevent cleanup on a remote host. Restore connectivity, inspect `status`, and run `stop` again before starting. A failed head cannot supervise the remaining workers.

### Cache boundaries

The private directory `nvme-fp8-d8-v1` stores prompt blocks per rank. A hit needs a compatible continuous prefix and matching shards. Disk space pressure can remove old entries. Missing blocks fall back to recomputation. Keep the rank order and model identity stable. Use fresh cache directories after an incompatible change. Treat cached conversation data as sensitive.
