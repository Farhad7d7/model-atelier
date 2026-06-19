$candidates = @("3.13", "3.12", "3.11", "3.10")

foreach ($version in $candidates) {
  $check = & py "-$version" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] < (3,14) else 1)" 2>$null
  if ($LASTEXITCODE -eq 0) {
    Write-Output "py -$version"
    exit 0
  }
}

$checkPath = Get-Command python -ErrorAction SilentlyContinue
if ($checkPath) {
  & python -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] < (3,14) else 1)" 2>$null
  if ($LASTEXITCODE -eq 0) {
    Write-Output "python"
    exit 0
  }
}

exit 1
