// docs-rag on Azure Container Apps.
//
// Resources: Log Analytics (logs), Azure Container Registry (image), a user-assigned
// managed identity with AcrPull (no registry passwords anywhere), a Container Apps
// environment, and the app itself.
//
// Deployed in two passes by .github/workflows/deploy-azure.yml:
//   1. deployApp=false  -> registry, identity, environment (the image doesn't exist yet)
//   2. az acr build     -> image built inside Azure from the repo's Dockerfile
//   3. deployApp=true   -> the container app, pulling that image via the identity
//
// Manual equivalent:
//   az deployment group create -g <rg> -f infra/main.bicep -p infra/main.bicepparam

targetScope = 'resourceGroup'

@description('Short name used to derive resource names.')
@minLength(3)
@maxLength(16)
param name string = 'docsrag'

param location string = resourceGroup().location

@description('Create the container app. False on the first pass, before the image exists.')
param deployApp bool = true

@description('Image tag in the registry, e.g. a git SHA.')
param imageTag string = 'latest'

@description('Anthropic API key for /ask. Empty disables answers; /search still works.')
@secure()
param anthropicApiKey string = ''

@description('Requests per minute per client for /ask (the paid endpoint).')
param askRatePerMin int = 20

@minValue(0)
@maxValue(10)
@description('0 lets the app scale to zero when idle (cold start loads the models, ~20-40 s).')
param minReplicas int = 1

@minValue(1)
@maxValue(20)
param maxReplicas int = 3

var suffix = uniqueString(resourceGroup().id, name)
// Registry names: 5-50 alphanumerics, globally unique.
var acrName = take('${name}${suffix}', 50)
var acrPullRoleId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  '7f951dda-4ed3-4680-a7ca-43fe172d538d'
)
var hasKey = !empty(anthropicApiKey)

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${name}-logs-${suffix}'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

resource acr 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: acrName
  location: location
  sku: { name: 'Basic' }
  properties: {
    adminUserEnabled: false // pulls use the managed identity below
  }
}

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${name}-id-${suffix}'
  location: location
}

resource acrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, identity.id, acrPullRoleId)
  scope: acr
  properties: {
    roleDefinitionId: acrPullRoleId
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource env 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${name}-env-${suffix}'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = if (deployApp) {
  name: '${name}-app'
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: { '${identity.id}': {} }
  }
  dependsOn: [acrPull]
  properties: {
    managedEnvironmentId: env.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false
      }
      registries: [
        {
          server: acr.properties.loginServer
          identity: identity.id
        }
      ]
      secrets: hasKey ? [{ name: 'anthropic-api-key', value: anthropicApiKey }] : []
    }
    template: {
      containers: [
        {
          name: 'docs-rag'
          image: '${acr.properties.loginServer}/docs-rag:${imageTag}'
          // bge-small + the BM25 index + the reranker weights fit comfortably in 2 GiB.
          resources: {
            cpu: json('1.0')
            memory: '2Gi'
          }
          env: concat(
            [
              { name: 'DOCS_RAG_LOG_FORMAT', value: 'json' }
              // Container Apps ingress sets X-Forwarded-For, so the limiter keys on
              // the real client instead of the proxy.
              { name: 'DOCS_RAG_TRUST_FORWARDED_FOR', value: '1' }
              { name: 'DOCS_RAG_ASK_RATE_PER_MIN', value: string(askRatePerMin) }
            ],
            hasKey ? [{ name: 'ANTHROPIC_API_KEY', secretRef: 'anthropic-api-key' }] : []
          )
          probes: [
            {
              type: 'Liveness'
              httpGet: { path: '/healthz', port: 8000 }
              periodSeconds: 30
            }
            {
              // Not ready until the models and index are loaded (lifespan warm-up).
              type: 'Readiness'
              httpGet: { path: '/readyz', port: 8000 }
              periodSeconds: 10
              failureThreshold: 3
            }
            {
              type: 'Startup'
              httpGet: { path: '/healthz', port: 8000 }
              periodSeconds: 5
              failureThreshold: 24 // up to 2 minutes to load models
            }
          ]
        }
      ]
      scale: {
        minReplicas: minReplicas
        maxReplicas: maxReplicas
        rules: [
          {
            // Retrieval is CPU-bound and serialised per process (~55 req/s measured,
            // evals/benchmarks/search_latency.json), so scale out on concurrency.
            name: 'http-concurrency'
            http: { metadata: { concurrentRequests: '8' } }
          }
        ]
      }
    }
  }
}

output acrName string = acr.name
output acrLoginServer string = acr.properties.loginServer
output appUrl string = deployApp ? 'https://${app!.properties.configuration.ingress.fqdn}' : ''
