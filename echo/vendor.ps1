# Retrieve only the pinned MIT redistribution in the official three package.
$ErrorActionPreference = 'Stop'
$archive = 'scratch/echo/three-r170.tgz'
Invoke-WebRequest -Uri 'https://registry.npmjs.org/three/-/three-0.170.0.tgz' -OutFile $archive
$sha = [System.Security.Cryptography.SHA512]::Create()
$actual = [Convert]::ToBase64String($sha.ComputeHash([IO.File]::ReadAllBytes((Resolve-Path $archive))))
if ($actual -cne 'FQK+LEpYc0fBD+J8g6oSEyyNzjp+Q7Ks1C568WWaoMRLW+TkNNWmenWeGgJjV105Gd+p/2ql1ZcjYvNiPZBhuQ==') {throw 'package integrity mismatch'}
New-Item -ItemType Directory -Force echo/vendor | Out-Null
tar -xf $archive -C echo/vendor --strip-components=1 package/LICENSE package/build/three.module.min.js
if ($LASTEXITCODE) {throw 'archive extraction failed'}
Get-ChildItem echo/vendor -Recurse -File | Select-Object Name,Length
