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
# Memory: the server is shared, so every container has a hard ceiling (measured peaks, 2026-12-06: worker 2.8 GB
# with the models, API about 0.1 GB once it loads none, Neo4j 0.5 GB). A container over its ceiling is the one that
# is killed and restarted, never a neighbour.
services:
  api:
    ports: !reset []
    networks: [default, coolify]
    mem_limit: 512m
    # The API is also on the shared coolify network, where the short name "redis" is Coolify's own Redis: name this
    # project's containers in full, so that the API can never reach a neighbour's service by its short name.
    environment: {ENTITYGRAPH_RATE_PER_S: "1", ENTITYGRAPH_RATE_BURST: "5", ENTITYGRAPH_QUERY_ON: worker,
                  ENTITYGRAPH_TRUST_PROXY: "1", REDIS_URL: "redis://entity-graph-demo-redis-1:6379/0",
                  NEO4J_URI: "bolt://entity-graph-demo-neo4j-1:7687"}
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
  neo4j:
    ports: !reset []
    mem_limit: 768m
    environment: {NEO4J_server_memory_heap_max__size: 256m, NEO4J_server_memory_pagecache_size: 128m}
  redis: {mem_limit: 128m}
  models: {mem_limit: 1g}
  worker:
    ports: !reset []
    mem_limit: 3g
    environment: {ENTITYGRAPH_QUERY_ON: worker}
networks: {coolify: {external: true}}
YAML
cd "$D/app"
NEO4J_PASSWORD=$(cat "$D/neo4j.pw") ENTITYGRAPH_LLM_ENABLED=0 \
  ENTITYGRAPH_QUERY_ON=worker docker compose -p entity-graph-demo -f compose.yaml -f compose.demo.yaml up -d --build --wait
# Anyone can post to the demo, so the graph and Redis are emptied every night (the schema stays). This project's own
# cron file; the shared demo-reset.sh of the other demos is not touched.
cat > "$D/reset.sh" <<'RESET'
#!/usr/bin/env bash
set -euo pipefail
echo "-- $(date '+%F %T') entity-graph demo reset"
docker exec entity-graph-demo-neo4j-1 cypher-shell -u neo4j -p "$(cat /data/apps/entity-graph/neo4j.pw)" \
  "MATCH (n) CALL { WITH n DETACH DELETE n } IN TRANSACTIONS OF 1000 ROWS"
docker exec entity-graph-demo-redis-1 redis-cli FLUSHALL
RESET
chmod 700 "$D/reset.sh"
printf '5 4 * * * root %s >> /var/log/entity-graph-demo-reset.log 2>&1\n' "$D/reset.sh" > /etc/cron.d/entity-graph-demo-reset
chmod 644 /etc/cron.d/entity-graph-demo-reset
echo "deployed entity-graph:$SHA"
REMOTE
