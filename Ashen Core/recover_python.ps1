# PowerShell 7 on Windows x64. Read TESTING.md and ask before use.
[CmdletBinding(DefaultParameterSetName='Local')]
param(
    [Parameter(Mandatory)][string]$NewFolder,
    [Parameter(Mandatory,ParameterSetName='Local')][string]$Archive,
    [Parameter(Mandatory,ParameterSetName='Online')][switch]$Download
)
$ErrorActionPreference='Stop'
if (!$IsWindows -or $PSVersionTable.PSVersion.Major -lt 7) {throw 'Use PowerShell 7 on Windows.'}
function Test-AshenPlainPath([string]$ItemPath) {
    $item = Get-Item -LiteralPath $ItemPath -Force
    $drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($item.FullName))
    if ($drive.DriveType -ne [IO.DriveType]::Fixed) {throw 'Use a local fixed disk.'}
    while ($null -ne $item) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'Linked path.'}
        if ($item.PSIsContainer) { $item=$item.Parent } else { $item=$item.Directory }
    }
}
$target=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($NewFolder)
Test-AshenPlainPath ([IO.Path]::GetDirectoryName($target))
if ($target.StartsWith($PSScriptRoot+'\',[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $target)) {throw 'Choose an unused folder outside Core.'}
if ($PSCmdlet.ParameterSetName -eq 'Online' -and !$Download) {throw 'Download permission needed.'}
New-Item -ItemType Directory -Path $target -ErrorAction Stop | Out-Null
Test-AshenPlainPath $target
$package=Join-Path $target 'python.zip'
if ($Download) {
    Invoke-WebRequest -Uri 'https://api.nuget.org/v3-flatcontainer/python/3.14.11/python.3.14.11.nupkg' -OutFile $package -MaximumRedirection 0
} else {
    Test-AshenPlainPath $Archive
    Copy-Item -LiteralPath $Archive -Destination $package
}
if ((Get-FileHash -LiteralPath $package -Algorithm SHA256).Hash -ne '8A4FA1EA5416120D30B6488AC4757CD0CCCA3F132E3B7DA22D696CCAD30090AE') {throw 'Wrong Python package.'}
$root=Join-Path $target 'LocalPython'
Expand-Archive -LiteralPath $package -DestinationPath $root -ErrorAction Stop
$exe=Join-Path $root 'tools\python.exe'
Test-AshenPlainPath $exe
if ((Get-FileHash -LiteralPath $exe).Hash -ne 'FC50E7DA042C5AFDF66DE615DDEB8AEEA12BBFE098EDD81B82340DBD9D8D0DA6') {throw 'Wrong Python executable.'}
$sig=Get-AuthenticodeSignature -LiteralPath $exe
if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch '^CN=Python Software Foundation,') {throw 'Python signature failed.'}
$seed=Join-Path $root 'tools\Lib\ensurepip\_bundled\pip-26.3-py3-none-any.whl'
if ((Get-FileHash -LiteralPath $seed).Hash -ne 'F3B60B20FFaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13') {throw 'Wrong Python bootstrap.'}
& $exe -I -B -c "import sys,platform,struct,venv,pip,ensurepip;sys.exit(0 if sys.version_info[:4]==(3,14,11,'final') and sys.implementation.name=='cpython' and sys.platform=='win32' and platform.machine().lower() in ('amd64','x86_64') and struct.calcsize('P')==8 and pip.__version__==ensurepip.version()=='26.3' else 1)"
if ($LASTEXITCODE -ne 0) {throw 'Interpreter or bootstrap check failed.'}
$exe
