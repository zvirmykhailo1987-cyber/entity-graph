#!/usr/bin/env bash
# Deploy (or redeploy) the entity-graph demo to the VPS, after the pattern of vitryny/demo_deploy.
#   bash deploy/deploy_demo.sh
# Builds ONLY from `git archive HEAD`. Creates/updates only: compose project "entity-graph-demo" and the dir
# /data/apps/entity-graph. The heavy model stays off on the VPS (ENTITYGRAPH_LLM_ENABLED=0): routed documents
# use the cassettes or fall back to the cheap path, so the demo has no running cost.
set -euo pipefail
IP=159.195.219.73
KEY="$HOME/.ssh/id_ed25519_netcup"
REPO=$(cd "$(dirname "$0")/.." && pwd)
HOST=entity-graph.$IP.sslip.io
rssh() { ssh -i "$KEY" -o BatchMode=yes root@$IP "$@"; }
SHA=$(git -C "$REPO" rev-parse --short=12 HEAD)
TAR=$(mktemp -u /tmp/eg-XXXX).tar
git -C "$REPO" archive --format=tar HEAD -o "$TAR"
rssh "mkdir -p /data/apps/entity-graph && chmod 700 /data/apps/entity-graph"
scp -q -i "$KEY" -o BatchMode=yes "$TAR" root@$IP:/tmp/eg-$SHA.tar
rm -f "$TAR"
echo "built from $REPO @ $SHA -> https://$HOST"
rssh SHA=$SHA HOST=$HOST bash -s <<'REMOTE'
set -euo pipefail
umask 077
D=/data/apps/entity-graph
rm -rf "$D/app" && mkdir -p "$D/app" && tar -xf /tmp/eg-$SHA.tar -C "$D/app" && rm -f /tmp/eg-$SHA.tar
[ -f "$D/neo4j.pw" ] || head -c 24 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' > "$D/neo4j.pw"
cat > "$D/app/compose.demo.yaml" <<YAML
services:
  api:
    ports: !reset []
    networks: [default, coolify]
    environment: {ENTITYGRAPH_RATE_PER_S: "1", ENTITYGRAPH_RATE_BURST: "5"}
    labels:
      traefik.enable: "true"
      traefik.docker.network: coolify
      traefik.http.routers.eg.entrypoints: https
      traefik.http.routers.eg.rule: Host(\`$HOST\`)
      traefik.http.routers.eg.tls: "true"
      traefik.http.routers.eg.tls.certresolver: letsencrypt
      traefik.http.middlewares.eg-hdr.headers.customresponseheaders.X-Robots-Tag: noindex, nofollow
      traefik.http.routers.eg.middlewares: eg-hdr
      traefik.http.services.eg.loadbalancer.server.port: "8000"
  neo4j: {ports: !reset []}
  worker: {ports: !reset []}
networks: {coolify: {external: true}}
YAML
cd "$D/app"
NEO4J_PASSWORD=$(cat "$D/neo4j.pw") ENTITYGRAPH_LLM_ENABLED=0 \
  docker compose -p entity-graph-demo -f compose.yaml -f compose.demo.yaml up -d --build --wait
echo "deployed entity-graph:$SHA"
REMOTE
