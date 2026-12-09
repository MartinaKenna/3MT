# Run in the user's PowerShell. No commit, fetch or push is performed.
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
function Invoke-ProjectGit {
    & git -c "safe.directory=$projectRoot" -C $projectRoot @args
    if ($LASTEXITCODE -ne 0) { throw "Git configuration failed; exit code $LASTEXITCODE" }
}
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot '.git'))) {
    Invoke-ProjectGit init
}
Invoke-ProjectGit config --local remote.origin.url 'https://gitlab.com/MartinaKenna/multi-agent-multi-camera-multi-target-tracking.git'
Invoke-ProjectGit config --local remote.origin.fetch '+refs/heads/*:refs/remotes/origin/*'
Invoke-ProjectGit config --local remote.origin.pushurl 'disabled://push-forbidden'
Invoke-ProjectGit remote -v
Write-Host 'Origin configured. Pushes disabled. No commits or pushes performed.'
