# Deploying to Azure Container Apps

`main.bicep` describes everything the service needs; `.github/workflows/deploy-azure.yml`
deploys it from a manual workflow run. CI compiles the template on every push
(`az bicep build`), so syntax and type errors are caught before a deploy is attempted.

## What gets created

| Resource | Why |
|---|---|
| Log Analytics workspace | Container stdout. The app logs JSON (`DOCS_RAG_LOG_FORMAT=json`), so `request_id`, `route`, `status` and `duration_ms` are queryable columns. |
| Container Registry (Basic, admin user off) | Holds the image. Built server-side with `az acr build`. |
| User-assigned managed identity + AcrPull | The app pulls its image with this identity. No registry password exists. |
| Container Apps environment | Managed ingress with TLS, revisions, autoscaling. |
| Container app | 1 vCPU / 2 GiB, liveness on `/healthz`, readiness on `/readyz` (not ready until models load), 1–3 replicas scaled on concurrent requests. |

Scaling on concurrency rather than CPU follows from the benchmark: retrieval is
serialised per process and saturates at about 55 req/s, so more replicas is the only
way to add throughput (`evals/benchmarks/search_latency.json`).

The Anthropic key is a Container Apps secret, exposed to the process as
`ANTHROPIC_API_KEY`. Without it the service still serves `/search`; `/ask` returns 503.

## One-time setup

```bash
RG=docs-rag-rg
az group create -n $RG -l canadacentral

# An app registration that GitHub Actions signs in as, via OIDC (no client secret).
APP_ID=$(az ad app create --display-name docs-rag-deploy --query appId -o tsv)
az ad sp create --id $APP_ID
az ad app federated-credential create --id $APP_ID --parameters '{
  "name": "github-main",
  "issuer": "https://token.actions.githubusercontent.com",
  "subject": "repo:<owner>/docs-rag:environment:production",
  "audiences": ["api://AzureADTokenExchange"]
}'

# Contributor to create resources; User Access Administrator for the AcrPull assignment.
SCOPE=$(az group show -n $RG --query id -o tsv)
az role assignment create --assignee $APP_ID --role Contributor --scope $SCOPE
az role assignment create --assignee $APP_ID --role "User Access Administrator" --scope $SCOPE
```

Then in the GitHub repo: create an environment named `production`, add the secrets
`AZURE_CLIENT_ID` (the `APP_ID`), `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` and
`ANTHROPIC_API_KEY`, and the variable `AZURE_RESOURCE_GROUP`. Run **Deploy to Azure**
from the Actions tab.

## Manual deploy

```bash
export ANTHROPIC_API_KEY=...          # read by main.bicepparam, never written to disk
az deployment group create -g $RG -f infra/main.bicep -p deployApp=false
ACR=$(az acr list -g $RG --query [0].name -o tsv)
az acr build -r $ACR -t docs-rag:v1 .
az deployment group create -g $RG -p infra/main.bicepparam -p imageTag=v1
```

## Cost

With `minReplicas=1`, one always-on 1 vCPU / 2 GiB replica plus a Basic registry. Set
`minReplicas=0` to scale to zero when idle; the first request after that waits for the
models to load (roughly 20–40 seconds).
