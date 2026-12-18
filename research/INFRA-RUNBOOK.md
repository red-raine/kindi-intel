# Infrastructure runbook: kiri, k3s, gitea, Harbor/lighteval, DNS (2026-12-18)

What was verified read-only on 2026-12-18, and the exact commands that need root. The harness refuses
`sudo` over ssh and the kubeconfigs are root-only, so nothing under "needs root" was run here.

## Verified state (read-only)

| host | what was found |
|---|---|
| `nyx` (192.168.8.109) | `kiri` installed (older CLI, has `kiri k8s start/stop/status/delete/set`); `kiri k8s status` → **"Kubernetes: not created"**; no `k3s`/`kubectl` binary; `docker` inactive; no `~/.kube`; `/` 915G, 738G free. Quadro K6000 driver 470.256.02 (earlier check). |
| `tye` (192.168.8.200) | `k3s v1.37.2+k3s1` active; API `*:6443` (also `192.168.8.210:16443`), etcd peer `:2380`; `/etc/rancher/k3s/k3s.yaml` root-only; `zcoder` in groups sudo(27), kiri(985), docker(986); `kiri` installed. HTTP 80 returns 404 (ingress/Traefik likely). |
| `lyre` (192.168.8.117) | `k3s v1.37.2+k3s1` active; API `*:6443`, peer `:2380`; kubeconfig root-only; `kiri` installed; USB `sda1` 3.6T label `media` mounted at `/mnt/media` (dirs `appdata`, `downloads`, `media`, `torrents`, `usenet`, owned `red`). Gitea **is up**: `http://192.168.8.117:3000/` → HTTP 200, `/api/v1/version` → `{"version":"28.1.0"}`. |
| old gitea | `192.168.8.217:3005` is unreachable; `lair/kindi-intel` and `red-raine/kindi-intel` return 404 on `192.168.8.117:3000` (not public or not migrated yet). |
| local Windows box | `kiri` 0.3.2: `kiri doctor` → engine/docker/http/https/storage all `ok`; `kiri ps` empty. `B:/datasets` has 56 entries incl. `clean/`, `traces/`, `zcode/`, `distilling/`, `wave26_pure/`, `tiny-code-stories-real-v3/`. |
| `crystal eyes` | not in `~/.ssh/config`; hostname/IP unknown here. |

## 1. `nyx`: kiri + k3s, join the cluster on `tye`/`lyre` (needs root)

Note: `kiri k8s start` makes a **single-node** k3s inside kiri; it does not join an existing cluster.
Use the host k3s **agent** on `nyx` and keep kiri as the container runtime. The user's request to
"set up nyx kiri + K3S in kiri to join the k3s master servers" has two paths:

**Path A (recommended): k3s agent on nyx, kiri for containers**

On `tye` (or whichever node is a server; both tye and lyre listen on 2380, both are servers):
```sh
sudo kubectl get nodes -o wide          # with KUBECONFIG=/etc/rancher/k3s/k3s.yaml
sudo cat /var/lib/rancher/k3s/server/node-token
# server URL: https://192.168.8.200:6443 (tye) or https://192.168.8.117:6443 (lyre)
```
On `nyx`:
```sh
# 1. stop the old dockerd and keep kiri as the runtime
sudo systemctl disable --now docker docker.socket containerd 2>/dev/null || true
kiri setup --use          # makes the kiri docker context active
# 2. install the k3s agent (single binary) and join tye
curl -sfL https://get.k3s.io | sudo INSTALL_K3S_EXEC="agent" \
  K3S_URL=https://192.168.8.200:6443 K3S_TOKEN=<token-from-tye> sh -
sudo systemctl status k3s
```
If the old `kiri` CLI on nyx lacks `setup`, update kiri from `https://runkiri.com/releases/` or run
`kiri setup --use` after upgrading.

**Path B: k3s agent inside a kiri container** (if you do not want a host install):
```sh
kiri run -d --name k3s-agent --restart always --privileged --network host \
  -v /var/lib/rancher/k3s:/var/lib/rancher/k3s \
  -e K3S_URL=https://192.168.8.200:6443 -e K3S_TOKEN=<token-from-tye> \
  rancher/k3s:v1.37.2-k3s1 agent
kiri logs -f k3s-agent
```
`kiri run` on Linux needs its VM; if it reports no VM, use Path A.

Check from `tye`:
```sh
sudo kubectl get nodes -o wide
sudo kubectl get pods -A
```

## 2. Give `zcoder` a kubeconfig, publish DNS

```sh
# on tye and lyre
sudo install -d -o zcoder -g zcoder /home/zcoder/.kube
sudo cp /etc/rancher/k3s/k3s.yaml /home/zcoder/.kube/config
sudo chown zcoder:zcoder /home/zcoder/.kube/config
sudo sed -i 's/127\.0\.0\.1/192.168.8.200/' /home/zcoder/.kube/config   # or .117 on lyre
# DNS: see what CoreDNS serves and what the LAN resolver is
kubectl get svc -A
kubectl -n kube-system get cm coredns -o yaml | head -60
resolvectl status 2>/dev/null | head -30 || cat /etc/resolv.conf
# test a service name from another node
getent hosts <service>.<namespace>.svc.cluster.local
```
Record the working DNS resolver and the names in this file once known.

## 3. Gitea on k3s with data on the lyre USB drive

Facts: gitea 28.1.0 answers on `lyre:3000`; the USB drive is `/mnt/media` on lyre (3.6T).
The move needs root on lyre/tye. Do not delete the old data before the new pod serves the same repos.

1. Find the current gitea data dir (on lyre): `sudo find /mnt/media -maxdepth 4 -iname '*gitea*'`
   and `ss -ltnp | grep 3000` / `sudo docker ps` / `sudo k3s crictl ps` to see what runs it now.
2. Create a hostPath/local PV on **lyre** pinned to lyre:
```yaml
# research/infra/gitea-pv.yaml (apply on the node with the USB drive)
apiVersion: v1
kind: PersistentVolume
metadata: {name: gitea-data}
spec:
  capacity: {storage: 500Gi}
  accessModes: [ReadWriteOnce]
  persistentVolumeReclaimPolicy: Retain
  hostPath: {path: /mnt/media/gitea, type: DirectoryOrCreate}
  nodeAffinity:
    required:
      nodeSelectorTerms:
      - matchExpressions:
        - {key: kubernetes.io/hostname, operator: In, values: [lyre]}
```
3. Deploy gitea (image `gitea/gitea:1.28` or the version matching 28.1.0, `GITEA__database__*` for its DB,
   `GITEA__server__ROOT_URL=http://192.168.8.117:3005/` or a NodePort 3005, `volumeMounts` at
   `/data`), with the nodeSelector `kubernetes.io/hostname: lyre`. If its MySQL/Postgres is also on the
   cluster, point it at that service.
4. Verify: `curl -s http://192.168.8.117:3005/api/v1/version`, log in, check the `lair/kindi-intel` repo
   and that the files are under `/mnt/media/gitea`.
5. Point the local remote at the new host:
   `git remote set-url gitea http://192.168.8.117:3005/lair/kindi-intel.git` (or :3000 if you keep
   the NodePort off).

## 4. Harbor and lighteval in kiri

Two tiers (`research/PIPELINE-PLAN.md` S5b). Compose stub: `research/infra/docker-compose.eval.yml`.
- **lm-eval / lighteval**: run in kiri (or a container) against a local checkpoint or an OpenAI-compatible
  endpoint. Set `MODEL_BASE_URL` (llama-swap / vLLM / OVMS) and map `B:/datasets` or
  checkpoints read-only. Local kiri is ready (`kiri doctor` all ok):
  ```sh
  kiri compose -f research/infra/docker-compose.eval.yml run --rm lm-eval
  kiri compose -f research/infra/docker-compose.eval.yml run --rm lighteval
  ```
  The first run pulls `python:3.11-slim` and pip-installs the eval packages; results land in
  `./eval_results` (path set by the compose volume).
- **Harbor** spawns its own task and verifier containers, so it needs a Docker socket on a Linux host
  (Docker or kiri). On `tye`/`lyre` run the compose `harbor-eval` service with
  `/var/run/docker.sock:/var/run/docker.sock`; on Windows Kiri the socket is inside the kiri VM
  (`/run/kiri/docker.sock` on the Linux side) — do not mount the Windows pipe. Run Harbor only on
  checkpoints that pass the static tier and the loss/gate checks (E6 -> E7).
- Environment: `MODEL_BASE_URL`, `MODEL_NAME`, `OPENAI_API_KEY=local-key`, `HF_TOKEN` (if HF datasets).

## 5. `crystal eyes` and kindi 1.1.4

Add the host to `~/.ssh/config` first (it is missing). Then install 1.1.4 via kiri using the same kiri
commands (`kiri ps`, `kiri exec`, `kiri compose`, `kiri k8s start`). On `nyx`, install 1.1.4 as-is first:
upstream supports the K6000 (cc 3.5) and the driver is 470.256.02.

## Not run / blocked

- No root command was run on nyx/tye/lyre: ssh sudo is refused by the harness guard.
- `kiri k8s start` on nyx was not run (it creates a single-node cluster, not a join).
- No gitea migration, k3s join, Harbor run or DNS change was applied.
