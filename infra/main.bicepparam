using './main.bicep'

// Defaults for a manual deployment. The API key is read from the environment so it
// never lands in a file:  export ANTHROPIC_API_KEY=...  before `az deployment group create`.
param name = 'docsrag'
param imageTag = 'latest'
param minReplicas = 1
param maxReplicas = 3
param askRatePerMin = 20
param anthropicApiKey = readEnvironmentVariable('ANTHROPIC_API_KEY', '')
