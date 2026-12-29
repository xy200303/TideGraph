# Run with pwsh. Observe the input and cache trees, including files a probe
# might create then immediately unlink. Changes outside the fixture are excluded.
param([string]$Native = "target/debug/_native.dll", [switch]$Postgres)
$ErrorActionPreference = "Stop"
$library = (Resolve-Path -LiteralPath $Native).Path
$parent = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$id = "tg-probe-" + [Guid]::NewGuid().ToString("N")
$root = (New-Item -ItemType Directory -Path (Join-Path $parent $id)).FullName
$cache = (New-Item -ItemType Directory -Path (Join-Path $root "cache")).FullName
$controlDir = (New-Item -ItemType Directory -Path (Join-Path $root "control")).FullName
[IO.File]::WriteAllText((Join-Path $cache "user"), "keep")
[IO.File]::WriteAllText((Join-Path $root "edges.csv"), "u,v,w,t,other`na,c,1,42,0`n")
[IO.File]::WriteAllText((Join-Path $root "nodes.csv"), "id`na`nb`nc`n")
# On Windows the first directory handle after fixture creation can report
# a delayed LastWrite notification even for stat(). Open it before observing.
function Get-PreflightSnapshot {
    $lastWrite = [IO.Directory]::GetLastWriteTimeUtc($cache).Ticks
    $lastWrite
    foreach ($name in "edges.csv","nodes.csv","cache/user") {
        $path = Join-Path $root $name
        [IO.File]::GetLastWriteTimeUtc($path).Ticks
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
    }
}
python -X utf8 -c "import os, sys; os.stat(sys.argv[1])" $cache
if ($LASTEXITCODE -ne 0) { throw "Cannot read cache directory metadata" }
$baseline = @(Get-PreflightSnapshot)
$watch = [IO.FileSystemWatcher]::new($root)
$watch.IncludeSubdirectories = $true
$watch.NotifyFilter = [IO.NotifyFilters]"FileName, DirectoryName, LastWrite, Size"
$types = "Created","Changed","Deleted","Renamed","Error"
try {
    foreach ($type in $types) {
        Register-ObjectEvent -InputObject $watch -EventName $type -SourceIdentifier "$id.$type" | Out-Null
    }
    $watch.EnableRaisingEvents = $true
    # Positive controls bracket the native call. Verify both create and delete
    # events in a subdirectory before accepting a zero-event result.
    function Invoke-PreflightWatcherControl([string]$name) {
        $path = Join-Path $controlDir $name
        [IO.File]::WriteAllText($path, "control")
        [IO.File]::Delete($path)
        $deadline = [DateTime]::UtcNow.AddSeconds(5)
        do {
            Start-Sleep -Milliseconds 50
            $seen = @(Get-Event | Where-Object {
                $_.SourceIdentifier.StartsWith("$id.") -and $_.SourceEventArgs.FullPath -eq $path
            } | ForEach-Object { $_.SourceIdentifier })
            if ($seen -contains "$id.Created" -and $seen -contains "$id.Deleted") { return }
        } while ([DateTime]::UtcNow -lt $deadline)
        throw "No control events for $path"
    }
    Invoke-PreflightWatcherControl "before"
    @'
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, sys.argv[1])
from test_pg_import import load_sdk
from ephemeral_pg import postgres

tg = load_sdk(Path(sys.argv[2]))
root = Path(sys.argv[3])
for cache in (root / "cache", root / "missing"):
    options = dict(src_col="u", dst_col="v", weight_col="w", nodes_csv=str(root / "nodes.csv"),
                   node_col="id", cache_dir=str(cache), chunk_nodes=1)
    for probe in ("metadata", "sample", "complete"):
        for directed, time in ((False, "t"), (True, "t"), (False, "other")):
            tg.preflight_import(str(root / "edges.csv"), probe=probe, directed=directed,
                                timestamp_col=time, **options)
    try:
        tg.preflight_import(str(root / "edges.csv"), probe="complete",
                            timestamp_col="missing", **options)
    except tg.InvalidArgumentError:
        pass
    else:
        raise AssertionError("missing timestamp accepted")
    tg.preflight_pg("", "SELECT 1, 2", cache_dir=str(cache))
if sys.argv[4] == "True":
    with tempfile.TemporaryDirectory(prefix="tg-probe-db-") as temp:
        with postgres(Path(temp)) as (dsn, log):
            result = tg.preflight_pg(dsn, "SELECT 1, 2, 1::real, 42::bigint",
                                     cache_dir=str(root / "cache"), explain_timeout_ms=2000)
            assert result["pg_estimate"]["edge_rows"] == 1
            assert "COPY (" not in log.read_text(encoding="utf8", errors="replace")
    print("Read-only PostgreSQL EXPLAIN completed")
print("20 CSV probes and two local PostgreSQL probes completed")
'@ | python -X utf8 - $PSScriptRoot $library $root $Postgres.IsPresent
    if ($LASTEXITCODE -ne 0) { throw "Preflight failed" }
    $observed = @(Get-PreflightSnapshot)
    if (Compare-Object -ReferenceObject $baseline -DifferenceObject $observed -SyncWindow 0) {
        throw "Fixture contents or modification times changed"
    }
    Invoke-PreflightWatcherControl "after"
    # Windows also reports a change to the parent of each control file.
    $controls = $controlDir, (Join-Path $controlDir "before"), (Join-Path $controlDir "after")
    $unexpected = @(Get-Event | Where-Object {
        $_.SourceIdentifier.StartsWith("$id.") -and
        ($_.SourceIdentifier -eq "$id.Error" -or $_.SourceEventArgs.FullPath -notin $controls)
    })
    if ($unexpected.Count) {
        $unexpected | ForEach-Object { Write-Output "$($_.SourceIdentifier) $($_.SourceEventArgs.FullPath)" }
        throw "Unexpected filesystem activity or watcher error"
    }
    Write-Output "Controls passed. Zero creates, changes, renames or deletions in the input and cache trees."
} finally {
    $watch.Dispose()
    foreach ($type in $types) {
        Unregister-Event -SourceIdentifier "$id.$type" -ErrorAction SilentlyContinue
        Remove-Event -SourceIdentifier "$id.$type" -ErrorAction SilentlyContinue
    }
    # Leave unexpected files for inspection. Only remove the fixture we own.
    if ([IO.Path]::GetFullPath($root) -eq (Join-Path $parent $id)) {
        foreach ($name in "edges.csv","nodes.csv","cache/user","control/before","control/after") {
            [IO.File]::Delete((Join-Path $root $name))
        }
        [IO.Directory]::Delete($controlDir, $false)
        [IO.Directory]::Delete($cache, $false)
        [IO.Directory]::Delete($root, $false)
    }
}
