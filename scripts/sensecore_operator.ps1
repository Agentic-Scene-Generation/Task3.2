[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Preflight', 'CciStatus', 'CciStart', 'CciStop', 'AcpList', 'AcpDescribe', 'AcpWorkers', 'AcpSubmit', 'AcpStop', 'AcpWait')]
    [string]$Action,

    [string]$Profile,
    [string]$Region,
    [string]$Workspace,
    [string]$CciAppName,
    [string]$JobName,
    [string]$JobUid,
    [string]$JobSpecPath,
    [string]$UserName,
    [string]$ReceiptPath,
    [int]$PollSeconds = 30,
    [int]$TimeoutMinutes = 180,
    [switch]$WaitForQuota,
    [switch]$DryRun,
    [switch]$Confirm
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Set-DefaultValue {
    param(
        [AllowNull()][string]$Current,
        [AllowNull()][string]$EnvironmentName,
        [Parameter(Mandatory = $true)][string]$Fallback
    )

    if (-not [string]::IsNullOrWhiteSpace($Current)) {
        return $Current
    }
    $environmentValue = [Environment]::GetEnvironmentVariable($EnvironmentName)
    if (-not [string]::IsNullOrWhiteSpace($environmentValue)) {
        return $environmentValue
    }
    return $Fallback
}

$Profile = Set-DefaultValue $Profile 'SENSECORE_PROFILE' 'default'
$Region = Set-DefaultValue $Region 'SENSECORE_REGION' 'cn-sh-01'
$Workspace = Set-DefaultValue $Workspace 'SENSECORE_WORKSPACE' 'p3-spatial-intelligence'
$CciAppName = Set-DefaultValue $CciAppName 'SENSECORE_CCI_APP_NAME' 'app-lka5dnuw'
$UserName = Set-DefaultValue $UserName 'SENSECORE_USER_NAME' 'L202500276'
$script:CciEndpoint = 'app-fb23fd5b0d534204b9719f4cbfc67483.ns-zhicheng-07d84deb.svc.cluster.local'

function Resolve-ScoBinary {
    $candidates = @()
    $configured = [Environment]::GetEnvironmentVariable('SCO_BIN')
    if (-not [string]::IsNullOrWhiteSpace($configured)) {
        $candidates += $configured
    }

    if ($env:OS -eq 'Windows_NT') {
        $candidates += (Join-Path $HOME '.sco\bin\sco.exe')
    } else {
        $candidates += (Join-Path $HOME '.sco/bin/sco')
    }

    $command = Get-Command 'sco' -ErrorAction SilentlyContinue
    if ($null -ne $command) {
        $candidates += $command.Source
    }

    foreach ($candidate in ($candidates | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -Unique)) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    throw 'SCO CLI was not found. Install SCO or set SCO_BIN to its executable path.'
}

$script:ScoBinary = Resolve-ScoBinary

function Get-DefaultReceiptPath {
    if (-not [string]::IsNullOrWhiteSpace($ReceiptPath)) {
        return $ReceiptPath
    }

    $localState = [Environment]::GetEnvironmentVariable('LOCALAPPDATA')
    if ([string]::IsNullOrWhiteSpace($localState)) {
        $localState = Join-Path $HOME '.local\state'
    }
    $directory = Join-Path $localState 'SceneRSI\sensecore_receipts'
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
    return (Join-Path $directory ("{0}_{1}.json" -f $Action.ToLowerInvariant(), (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')))
}

function Invoke-Sco {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)

    # Windows PowerShell surfaces native stderr as ErrorRecords even on success.
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $output = @(& $script:ScoBinary @Arguments 2>&1)
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousPreference
    }
    $text = ($output | ForEach-Object { [string]$_ }) -join "`n"
    if ($exitCode -ne 0) {
        $safeText = $text -replace '(?i)(access[_-]?key[_-]?secret|secret[_-]?access[_-]?key|authorization|bearer|token|password)(\s*[:=]\s*)\S+', '$1$2<REDACTED>'
        if ($safeText.Length -gt 1200) {
            $safeText = $safeText.Substring(0, 1200)
        }
        throw "SCO command failed with exit code $exitCode. $safeText"
    }
    return $output
}

function Invoke-ScoJson {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)

    $output = Invoke-Sco $Arguments
    $text = ($output | ForEach-Object { [string]$_ }) -join "`n"
    try {
        return ($text | ConvertFrom-Json)
    } catch {
        throw "SCO did not return valid JSON for command '$($Arguments -join ' ')'."
    }
}

function Get-CommonArguments {
    return @('--profile', $Profile, '--region', $Region)
}

function Get-OptionalPropertyValue {
    param(
        [Parameter(Mandatory = $true)]$Object,
        [Parameter(Mandatory = $true)][string]$Name
    )

    if ($null -eq $Object -or $null -eq $Object.PSObject.Properties[$Name]) {
        return $null
    }
    return $Object.PSObject.Properties[$Name].Value
}

function Get-CciDetails {
    $arguments = @('cci', 'apps', 'describe', $CciAppName, '--workspace-name', $Workspace, '-o', 'json') + (Get-CommonArguments)
    return Invoke-ScoJson $arguments
}

function Convert-CciSummary {
    param([Parameter(Mandatory = $true)]$Details)

    $gpuCount = $null
    if ($null -ne $Details.template.resource_spec.requests.device) {
        $deviceRequest = $Details.template.resource_spec.requests.device
        if ($deviceRequest -is [string]) {
            $deviceRequest = $deviceRequest | ConvertFrom-Json
        }
        $gpuCount = $deviceRequest.number
    }
    $container = @($Details.template.containers)[0]
    return [ordered]@{
        name = $Details.name
        display_name = $Details.display_name
        uid = $Details.uid
        state = $Details.state
        ready_replicas = $Details.ready_replicas
        replicas = $Details.replicas
        gpu_count = $gpuCount
        cpu = $container.resource_request.cpu
        memory = $container.resource_request.memory
        zone = $Details.resource_pool.available_zone
        cluster = $Details.resource_pool.display_name
        endpoint = $script:CciEndpoint
    }
}

function Get-AcpListDetails {
    $arguments = @(
        'acp', 'jobs', 'list',
        '--workspace-name', $Workspace,
        '--user-name', $UserName,
        '--page-size', '100',
        '-o', 'json'
    ) + (Get-CommonArguments)
    return Invoke-ScoJson $arguments
}

function Convert-AcpSummary {
    param([Parameter(Mandatory = $true)]$Job)

    $poolObject = Get-OptionalPropertyValue $Job 'resource_pool'
    $pool = Get-OptionalPropertyValue $poolObject 'display_name'
    return [ordered]@{
        name = Get-OptionalPropertyValue $Job 'name'
        display_name = Get-OptionalPropertyValue $Job 'display_name'
        uid = Get-OptionalPropertyValue $Job 'uid'
        state = Get-OptionalPropertyValue $Job 'state'
        create_time = Get-OptionalPropertyValue $Job 'create_time'
        start_time = Get-OptionalPropertyValue $Job 'start_time'
        complete_time = Get-OptionalPropertyValue $Job 'complete_time'
        update_time = Get-OptionalPropertyValue $Job 'update_time'
        zone = Get-OptionalPropertyValue $Job 'zone'
        resource_pool = $pool
        worker_count = @((Get-OptionalPropertyValue $Job 'roles')).Count
        workspace = Get-OptionalPropertyValue $Job 'workspace_name'
    }
}

function Write-Receipt {
    param([Parameter(Mandatory = $true)]$Payload)

    $path = Get-DefaultReceiptPath
    $parent = Split-Path -Parent $path
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    $Payload | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $path -Encoding UTF8
    return $path
}

function Require-Confirmation {
    if (-not $Confirm -and -not $DryRun) {
        throw "Action '$Action' changes a SenseCore resource. Re-run with -Confirm after checking the target."
    }
}

function Read-JobSpec {
    if ([string]::IsNullOrWhiteSpace($JobSpecPath)) {
        throw '-JobSpecPath is required for AcpSubmit.'
    }
    if (-not (Test-Path -LiteralPath $JobSpecPath -PathType Leaf)) {
        throw "Job spec not found: $JobSpecPath"
    }
    return Get-Content -LiteralPath $JobSpecPath -Raw | ConvertFrom-Json
}

function Add-OptionalArgument {
    param(
        [Parameter(Mandatory = $true)][System.Collections.Generic.List[string]]$Arguments,
        [Parameter(Mandatory = $true)][string]$Name,
        [AllowNull()][string]$Value
    )
    if (-not [string]::IsNullOrWhiteSpace($Value)) {
        $Arguments.Add($Name)
        $Arguments.Add($Value)
    }
}

function Submit-AcpJob {
    Require-Confirmation
    $spec = Read-JobSpec
    foreach ($field in @('job_name', 'aec2_name', 'container_image_url', 'training_framework', 'worker_spec')) {
        if ([string]::IsNullOrWhiteSpace([string]$spec.$field)) {
            throw "Job spec field '$field' is required."
        }
    }

    $arguments = [System.Collections.Generic.List[string]]::new()
    foreach ($item in @('acp', 'jobs', 'create', '--workspace-name', $Workspace, '--aec2-name', [string]$spec.aec2_name, '--job-name', [string]$spec.job_name, '--container-image-url', [string]$spec.container_image_url, '--training-framework', [string]$spec.training_framework, '--worker-spec', [string]$spec.worker_spec)) {
        $arguments.Add($item)
    }
    $workerNodes = Get-OptionalPropertyValue $spec 'worker_nodes'
    $priority = Get-OptionalPropertyValue $spec 'priority'
    $quotaType = Get-OptionalPropertyValue $spec 'quota_type'
    $enableFaultTolerance = Get-OptionalPropertyValue $spec 'enable_fault_tolerance'
    $retryTimes = Get-OptionalPropertyValue $spec 'retry_times'
    $restartTimes = Get-OptionalPropertyValue $spec 'restart_times'
    if ($null -eq $retryTimes -and $null -ne $restartTimes) {
        $retryTimes = $restartTimes
    }
    $commandValue = Get-OptionalPropertyValue $spec 'command'
    $storageMountValue = Get-OptionalPropertyValue $spec 'storage_mount'
    $environmentValue = Get-OptionalPropertyValue $spec 'env'
    if ($null -ne $workerNodes) {
        $arguments.Add('--worker-nodes')
        $arguments.Add([string]$workerNodes)
    }
    if ($null -ne $priority) {
        $arguments.Add('--priority')
        $arguments.Add([string]$priority)
    }
    if ($null -ne $quotaType) {
        $arguments.Add('--quota-type')
        $arguments.Add([string]$quotaType)
    }
    if ($enableFaultTolerance -eq $true) {
        $arguments.Add('--enable-fault-tolerance=true')
    }
    if ($null -ne $retryTimes) {
        # Note: `sco acp jobs create --help` Synopsis mentions `--restart-times`,
        # but the actual CLI flag accepted by cobra is `--retry-times`.
        $arguments.Add('--retry-times')
        $arguments.Add([string]$retryTimes)
    }
    if ($WaitForQuota) {
        $arguments.Add('--wait')
    }
    if ($null -ne $commandValue) {
        $command = if ($commandValue -is [System.Array]) { (@($commandValue) -join ';') } else { [string]$commandValue }
        $arguments.Add('--command')
        $arguments.Add($command)
    }
    if ($null -ne $storageMountValue) {
        $mount = if ($storageMountValue -is [System.Array]) { (@($storageMountValue) -join ',') } else { [string]$storageMountValue }
        $arguments.Add('--storage-mount')
        $arguments.Add($mount)
    }
    if ($null -ne $environmentValue) {
        $envItems = @()
        foreach ($property in $environmentValue.PSObject.Properties) {
            if ([string]$property.Value -match '[,\r\n]') {
                throw "Job environment value for '$($property.Name)' contains a comma or newline and cannot be passed safely through SCO CLI."
            }
            $envItems += "{0}={1}" -f $property.Name, $property.Value
        }
        if ($envItems.Count -gt 0) {
            $arguments.Add('--env')
            $arguments.Add(($envItems -join ','))
        }
    }
    foreach ($item in (Get-CommonArguments)) {
        $arguments.Add($item)
    }
    # This SCO build rejects `--format` for `acp jobs create` in both the
    # trailing and global positions. Let the command return its native output
    # and preserve the submitted-job reconciliation through read-only describe.
    if ($DryRun) {
        $safeArguments = @()
        $redactNext = $false
        foreach ($argument in $arguments) {
            if ($redactNext) {
                $safeArguments += '<REDACTED_ENV>'
                $redactNext = $false
                continue
            }
            $safeArguments += $argument
            if ($argument -eq '--env') {
                $redactNext = $true
            }
        }
        return [ordered]@{
            operation = 'acp_submit_dry_run'
            would_submit = $true
            command_arguments = $safeArguments
            source = 'sco_noninteractive_profile'
            timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
        }
    }

    $rawOutput = Invoke-Sco $arguments.ToArray()
    $rawText = ($rawOutput | ForEach-Object { [string]$_ }) -join "`n"
    $jobSummary = $null
    try {
        $response = $rawText | ConvertFrom-Json
        $jobSummary = Convert-AcpSummary $response
    } catch {
        $jobSummary = [ordered]@{
            display_name = [string]$spec.job_name
            raw_submit_output = $rawText
            reconcile_required = $true
        }
    }
    $summary = [ordered]@{
        operation = 'acp_submit'
        submitted = $true
        job = $jobSummary
        source = 'sco_noninteractive_profile'
        timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
    }
    $summary.receipt = Write-Receipt $summary
    return $summary
}

function Wait-AcpJob {
    if ([string]::IsNullOrWhiteSpace($JobName) -and [string]::IsNullOrWhiteSpace($JobUid)) {
        throw 'Provide -JobName or -JobUid for AcpWait.'
    }
    $deadline = (Get-Date).ToUniversalTime().AddMinutes($TimeoutMinutes)
    $terminalStates = @('SUCCEEDED', 'FAILED', 'STOPPED', 'DELETED', 'SUSPENDED')
    while ($true) {
        $details = if (-not [string]::IsNullOrWhiteSpace($JobUid)) {
            Invoke-ScoJson (@('acp', 'jobs', 'describe', '--workspace-name', $Workspace, '--job-uid', $JobUid, '-o', 'json') + (Get-CommonArguments))
        } else {
            Invoke-ScoJson (@('acp', 'jobs', 'describe', $JobName, '--workspace-name', $Workspace, '-o', 'json') + (Get-CommonArguments))
        }
        $summary = Convert-AcpSummary $details
        Write-Verbose (($summary | ConvertTo-Json -Depth 20))
        if ($terminalStates -contains [string]$summary.state) {
            $receipt = [ordered]@{
                operation = 'acp_wait'
                completed = $true
                job = $summary
                source = 'sco_noninteractive_profile'
                timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
            }
            $receipt.receipt = Write-Receipt $receipt
            return $receipt
        }
        if ((Get-Date).ToUniversalTime() -ge $deadline) {
            throw "Timed out waiting for ACP job '$($summary.name)' after $TimeoutMinutes minutes."
        }
        Start-Sleep -Seconds $PollSeconds
    }
}

$result = switch ($Action) {
    'Preflight' {
        $doctorOutput = Invoke-Sco (@('doctor', '--json') + (Get-CommonArguments))
        $doctorText = ($doctorOutput | ForEach-Object { [string]$_ }) -join "`n"
        $doctor = $doctorText | ConvertFrom-Json
        $doctorFailures = @($doctor | Where-Object { $_.status -eq 'fail' })
        if ($doctorFailures.Count -gt 0) {
            throw 'SCO doctor reported a failure. Run sco doctor --json for details.'
        }
        $cciDetails = Get-CciDetails
        $cciSummary = Convert-CciSummary $cciDetails
        if ($cciSummary.state -ne 'RUNNING') {
            throw "CCI preflight failed because state is '$($cciSummary.state)', expected RUNNING."
        }
        if ([int]$cciSummary.ready_replicas -ne [int]$cciSummary.replicas) {
            throw "CCI preflight failed because ready replicas are $($cciSummary.ready_replicas)/$($cciSummary.replicas)."
        }
        if ([int]$cciSummary.gpu_count -ne 0) {
            throw "CCI preflight failed because GPU count is $($cciSummary.gpu_count). This project reserves CCI for CPU-only work."
        }
        if ($cciSummary.endpoint -ne $script:CciEndpoint) {
            throw "CCI preflight failed because the endpoint does not match the approved CPU CCI route."
        }
        $acpJobs = Get-AcpListDetails
        $jobCount = @($acpJobs).Count
        $preflight = [ordered]@{
            operation = 'preflight'
            authenticated_api = $true
            source = 'sco_noninteractive_profile'
            profile = $Profile
            region = $Region
            workspace = $Workspace
            cci = $cciSummary
            acp = [ordered]@{
                api_reachable = $true
                visible_job_count = $jobCount
                user_name = $UserName
            }
            doctor_failures = $doctorFailures.Count
            timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
        }
        $preflight.receipt = Write-Receipt $preflight
        $preflight
    }
    'CciStatus' {
        $summary = [ordered]@{
            operation = 'cci_status'
            cci = Convert-CciSummary (Get-CciDetails)
            source = 'sco_noninteractive_profile'
            timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
        }
        $summary.receipt = Write-Receipt $summary
        $summary
    }
    'CciStart' {
        Require-Confirmation
        Invoke-Sco (@('cci', 'apps', 'start', $CciAppName, '--workspace-name', $Workspace) + (Get-CommonArguments)) | Out-Null
        $summary = [ordered]@{ operation = 'cci_start'; cci = Convert-CciSummary (Get-CciDetails); timestamp_utc = (Get-Date).ToUniversalTime().ToString('o') }
        $summary.receipt = Write-Receipt $summary
        $summary
    }
    'CciStop' {
        Require-Confirmation
        Invoke-Sco (@('cci', 'apps', 'stop', $CciAppName, '--workspace-name', $Workspace) + (Get-CommonArguments)) | Out-Null
        $summary = [ordered]@{ operation = 'cci_stop'; cci_app = $CciAppName; timestamp_utc = (Get-Date).ToUniversalTime().ToString('o') }
        $summary.receipt = Write-Receipt $summary
        $summary
    }
    'AcpList' {
        $jobs = Get-AcpListDetails
        $summary = [ordered]@{
            operation = 'acp_list'
            source = 'sco_noninteractive_profile'
            workspace = $Workspace
            jobs = @($jobs | ForEach-Object { Convert-AcpSummary $_ })
            timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
        }
        $summary.receipt = Write-Receipt $summary
        $summary
    }
    'AcpDescribe' {
        if ([string]::IsNullOrWhiteSpace($JobName) -and [string]::IsNullOrWhiteSpace($JobUid)) {
            throw 'Provide -JobName or -JobUid for AcpDescribe.'
        }
        $details = if (-not [string]::IsNullOrWhiteSpace($JobUid)) {
            Invoke-ScoJson (@('acp', 'jobs', 'describe', '--workspace-name', $Workspace, '--job-uid', $JobUid, '-o', 'json') + (Get-CommonArguments))
        } else {
            Invoke-ScoJson (@('acp', 'jobs', 'describe', $JobName, '--workspace-name', $Workspace, '-o', 'json') + (Get-CommonArguments))
        }
        $summary = [ordered]@{ operation = 'acp_describe'; source = 'sco_noninteractive_profile'; job = Convert-AcpSummary $details; timestamp_utc = (Get-Date).ToUniversalTime().ToString('o') }
        $summary.receipt = Write-Receipt $summary
        $summary
    }
    'AcpWorkers' {
        if ([string]::IsNullOrWhiteSpace($JobName)) {
            throw '-JobName is required for AcpWorkers.'
        }
        $workerOutput = Invoke-Sco (@('acp', 'jobs', 'get-workers', $JobName, '--workspace-name', $Workspace) + (Get-CommonArguments))
        $workerTable = ($workerOutput | ForEach-Object { [string]$_ }) -join "`n"
        $summary = [ordered]@{ operation = 'acp_workers'; source = 'sco_noninteractive_profile'; job_name = $JobName; worker_table = $workerTable; timestamp_utc = (Get-Date).ToUniversalTime().ToString('o') }
        $summary.receipt = Write-Receipt $summary
        $summary
    }
    'AcpSubmit' { Submit-AcpJob }
    'AcpStop' {
        Require-Confirmation
        if ([string]::IsNullOrWhiteSpace($JobName)) {
            throw '-JobName is required for AcpStop.'
        }
        Invoke-Sco (@('acp', 'jobs', 'stop', $JobName, '--workspace-name', $Workspace) + (Get-CommonArguments)) | Out-Null
        $summary = [ordered]@{ operation = 'acp_stop'; job_name = $JobName; timestamp_utc = (Get-Date).ToUniversalTime().ToString('o') }
        $summary.receipt = Write-Receipt $summary
        $summary
    }
    'AcpWait' { Wait-AcpJob }
}

$result | ConvertTo-Json -Depth 30
