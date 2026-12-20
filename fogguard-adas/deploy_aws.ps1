param(
    [string]$Region = "us-east-1",
    [string]$AppName = "fogvision-adas"
)

$ErrorActionPreference = "Stop"

function Invoke-AwsCheck {
    param([string[]]$ArgsList)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $AWS @ArgsList 2>&1 | Out-Null
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Resolve-AwsCli {
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Amazon\AWSCLIV2\aws.exe",
        "C:\Program Files\Amazon\AWSCLIV2\aws.exe",
        "aws"
    )
    foreach ($c in $candidates) {
        if ($c -eq "aws" -and (Get-Command aws -ErrorAction SilentlyContinue)) { return "aws" }
        if (Test-Path $c) { return $c }
    }
    throw "AWS CLI not found. Install via: winget install -e --id Amazon.AWSCLI"
}

$AWS = Resolve-AwsCli
$ProjectDir = $PSScriptRoot
$RepoRoot = Split-Path -Parent $ProjectDir

Write-Host "1. Verifying AWS identity..." -ForegroundColor Cyan
$identityJson = & $AWS sts get-caller-identity --output json
if ($LASTEXITCODE -ne 0) { throw "AWS CLI is not authenticated. Run 'aws configure' or 'aws login' first." }
$identity = $identityJson | ConvertFrom-Json
$AccountId = $identity.Account
Write-Host "   Account: $AccountId | Region: $Region"

$EcrRepo = "$AppName-api"
$EcrRegistry = "$AccountId.dkr.ecr.$Region.amazonaws.com"
$ImageUri = "$EcrRegistry/${EcrRepo}:latest"
$BucketName = "$AppName-src-$AccountId-$Region"
$CodeBuildRoleName = "$AppName-codebuild-role"
$LambdaRoleName = "$AppName-lambda-role"
$CodeBuildProject = "$AppName-build"
$LambdaName = "$AppName-api"

Write-Host "2. Ensuring ECR repository ($EcrRepo)..." -ForegroundColor Cyan
if (-not (Invoke-AwsCheck @("ecr","describe-repositories","--repository-names",$EcrRepo,"--region",$Region))) {
    & $AWS ecr create-repository --repository-name $EcrRepo --region $Region --image-scanning-configuration scanOnPush=false | Out-Null
}
$lifecycleFile = Join-Path $env:TEMP "$AppName-ecr-lifecycle.json"
[System.IO.File]::WriteAllText($lifecycleFile, '{"rules":[{"rulePriority":1,"description":"Keep last 2 images","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":2},"action":{"type":"expire"}}]}')
& $AWS ecr put-lifecycle-policy --repository-name $EcrRepo --region $Region --lifecycle-policy-text "file://$lifecycleFile" | Out-Null

Write-Host "3. Ensuring S3 source bucket ($BucketName)..." -ForegroundColor Cyan
if (-not (Invoke-AwsCheck @("s3api","head-bucket","--bucket",$BucketName,"--region",$Region))) {
    if ($Region -eq "us-east-1") {
        & $AWS s3api create-bucket --bucket $BucketName --region $Region | Out-Null
    } else {
        & $AWS s3api create-bucket --bucket $BucketName --region $Region --create-bucket-configuration LocationConstraint=$Region | Out-Null
    }
}

Write-Host "4. Packaging backend source & ONNX models for AWS CodeBuild..." -ForegroundColor Cyan
$StageDir = Join-Path $env:TEMP "$AppName-src-stage"
if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
New-Item -ItemType Directory -Force "$StageDir\fogguard-adas\app", "$StageDir\fogguard-adas\models" | Out-Null
Copy-Item "$ProjectDir\app\*.py" "$StageDir\fogguard-adas\app\" -Force
Copy-Item "$ProjectDir\models\*.onnx" "$StageDir\fogguard-adas\models\" -Force
Copy-Item "$ProjectDir\Dockerfile", "$ProjectDir\requirements-lambda.txt", "$ProjectDir\buildspec.yml" "$StageDir\fogguard-adas\" -Force

$SrcZip = Join-Path $env:TEMP "$AppName-src.zip"
if (Test-Path $SrcZip) { Remove-Item $SrcZip -Force }
Compress-Archive -Path "$StageDir\*" -DestinationPath $SrcZip -Force
& $AWS s3 cp $SrcZip "s3://$BucketName/source.zip" --region $Region | Out-Null

Write-Host "5. Ensuring IAM roles..." -ForegroundColor Cyan
$cbTrustFile = Join-Path $env:TEMP "$AppName-cb-trust.json"
[System.IO.File]::WriteAllText($cbTrustFile, '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"codebuild.amazonaws.com"},"Action":"sts:AssumeRole"}]}')
if (-not (Invoke-AwsCheck @("iam","get-role","--role-name",$CodeBuildRoleName))) {
    & $AWS iam create-role --role-name $CodeBuildRoleName --assume-role-policy-document "file://$cbTrustFile" | Out-Null
}
$cbPolicyFile = Join-Path $env:TEMP "$AppName-cb-policy.json"
$cbPolicyJson = @{
    Version = "2012-10-17"
    Statement = @(
        @{ Effect = "Allow"; Action = @("logs:CreateLogGroup","logs:CreateLogStream","logs:PutLogEvents"); Resource = "*" },
        @{ Effect = "Allow"; Action = @("s3:GetObject","s3:GetObjectVersion","s3:GetBucketLocation"); Resource = @("arn:aws:s3:::$BucketName","arn:aws:s3:::$BucketName/*") },
        @{ Effect = "Allow"; Action = @("ecr:GetAuthorizationToken"); Resource = "*" },
        @{ Effect = "Allow"; Action = @("ecr:BatchCheckLayerAvailability","ecr:CompleteLayerUpload","ecr:InitiateLayerUpload","ecr:PutImage","ecr:UploadLayerPart"); Resource = "arn:aws:ecr:${Region}:${AccountId}:repository/$EcrRepo" },
        @{ Effect = "Allow"; Action = @("lambda:UpdateFunctionCode"); Resource = "arn:aws:lambda:${Region}:${AccountId}:function:$LambdaName" }
    )
} | ConvertTo-Json -Depth 5
[System.IO.File]::WriteAllText($cbPolicyFile, $cbPolicyJson)
& $AWS iam put-role-policy --role-name $CodeBuildRoleName --policy-name "$AppName-cb-policy" --policy-document "file://$cbPolicyFile" | Out-Null

$lambdaTrustFile = Join-Path $env:TEMP "$AppName-lambda-trust.json"
[System.IO.File]::WriteAllText($lambdaTrustFile, '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}')
if (-not (Invoke-AwsCheck @("iam","get-role","--role-name",$LambdaRoleName))) {
    & $AWS iam create-role --role-name $LambdaRoleName --assume-role-policy-document "file://$lambdaTrustFile" | Out-Null
}
& $AWS iam attach-role-policy --role-name $LambdaRoleName --policy-arn "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole" | Out-Null
Start-Sleep -Seconds 8

$CbRoleArn = "arn:aws:iam::${AccountId}:role/$CodeBuildRoleName"
$LambdaRoleArn = "arn:aws:iam::${AccountId}:role/$LambdaRoleName"

Write-Host "6. Building container image in AWS CodeBuild (Free Tier)..." -ForegroundColor Cyan
$cbProjFile = Join-Path $env:TEMP "$AppName-cb-project.json"
$cbProjJson = @{
    name = $CodeBuildProject
    source = @{ type = "S3"; location = "$BucketName/source.zip"; buildspec = "fogguard-adas/buildspec.yml" }
    artifacts = @{ type = "NO_ARTIFACTS" }
    environment = @{
        type = "LINUX_CONTAINER"
        image = "aws/codebuild/standard:7.0"
        computeType = "BUILD_GENERAL1_SMALL"
        privilegedMode = $true
        environmentVariables = @(
            @{ name = "AWS_DEFAULT_REGION"; value = $Region; type = "PLAINTEXT" },
            @{ name = "ECR_REGISTRY"; value = $EcrRegistry; type = "PLAINTEXT" },
            @{ name = "ECR_REPO"; value = $EcrRepo; type = "PLAINTEXT" },
            @{ name = "IMAGE_TAG"; value = "latest"; type = "PLAINTEXT" },
            @{ name = "LAMBDA_FUNCTION_NAME"; value = $LambdaName; type = "PLAINTEXT" }
        )
    }
    serviceRole = $CbRoleArn
} | ConvertTo-Json -Depth 6
[System.IO.File]::WriteAllText($cbProjFile, $cbProjJson)

$existingCb = (& $AWS codebuild batch-get-projects --names $CodeBuildProject --region $Region --output json | ConvertFrom-Json)
if ($existingCb.projects.Count -eq 0) {
    & $AWS codebuild create-project --region $Region --cli-input-json "file://$cbProjFile" | Out-Null
} else {
    & $AWS codebuild update-project --region $Region --cli-input-json "file://$cbProjFile" | Out-Null
}

$buildStart = & $AWS codebuild start-build --project-name $CodeBuildProject --region $Region --output json | ConvertFrom-Json
$BuildId = $buildStart.build.id
Write-Host "   CodeBuild started: $BuildId"

while ($true) {
    Start-Sleep -Seconds 15
    $b = (& $AWS codebuild batch-get-builds --ids $BuildId --region $Region --output json | ConvertFrom-Json).builds[0]
    Write-Host "   Build status: $($b.buildStatus) ($($b.currentPhase))"
    if ($b.buildStatus -ne "IN_PROGRESS") {
        if ($b.buildStatus -ne "SUCCEEDED") { throw "CodeBuild failed with status: $($b.buildStatus)" }
        break
    }
}

Write-Host "7. Deploying AWS Lambda Function ($LambdaName)..." -ForegroundColor Cyan
if (-not (Invoke-AwsCheck @("lambda","get-function","--function-name",$LambdaName,"--region",$Region))) {
    & $AWS lambda create-function --function-name $LambdaName --package-type Image --code ImageUri=$ImageUri --role $LambdaRoleArn --timeout 60 --memory-size 3008 --region $Region | Out-Null
} else {
    & $AWS lambda update-function-code --function-name $LambdaName --image-uri $ImageUri --region $Region | Out-Null
    & $AWS lambda wait function-updated-v2 --function-name $LambdaName --region $Region
    & $AWS lambda update-function-configuration --function-name $LambdaName --timeout 60 --memory-size 3008 --region $Region | Out-Null
}
& $AWS lambda wait function-active-v2 --function-name $LambdaName --region $Region

$fnUrlObj = $null
$prevErr = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$fnUrlRaw = & $AWS lambda get-function-url-config --function-name $LambdaName --region $Region --output json 2>$null
if ($LASTEXITCODE -eq 0 -and $fnUrlRaw) { $fnUrlObj = $fnUrlRaw | ConvertFrom-Json }
$ErrorActionPreference = $prevErr
if (-not $fnUrlObj) {
    $fnUrlObj = & $AWS lambda create-function-url-config --function-name $LambdaName --auth-type NONE --region $Region --output json | ConvertFrom-Json
}
Invoke-AwsCheck @("lambda","add-permission","--function-name",$LambdaName,"--statement-id","FunctionURLAllowPublicAccess","--action","lambda:InvokeFunctionUrl","--principal","*","--function-url-auth-type","NONE","--region",$Region) | Out-Null
Invoke-AwsCheck @("lambda","add-permission","--function-name",$LambdaName,"--statement-id","FunctionAllowPublicInvoke","--action","lambda:InvokeFunction","--principal","*","--region",$Region) | Out-Null

$BackendUrl = $fnUrlObj.FunctionUrl.TrimEnd("/")
Write-Host "   Backend Lambda URL: $BackendUrl" -ForegroundColor Green

Write-Host "8. Deploying Frontend to AWS Amplify Hosting (Free Tier)..." -ForegroundColor Cyan
$apps = (& $AWS amplify list-apps --region $Region --output json | ConvertFrom-Json).apps
$app = $apps | Where-Object { $_.name -eq "$AppName-web" } | Select-Object -First 1
if (-not $app) {
    $app = (& $AWS amplify create-app --name "$AppName-web" --region $Region --output json | ConvertFrom-Json).app
}
$AmplifyAppId = $app.appId

if (-not (Invoke-AwsCheck @("amplify","get-branch","--app-id",$AmplifyAppId,"--branch-name","main","--region",$Region))) {
    & $AWS amplify create-branch --app-id $AmplifyAppId --branch-name main --region $Region | Out-Null
}

$FeStage = Join-Path $env:TEMP "$AppName-fe-stage"
if (Test-Path $FeStage) { Remove-Item $FeStage -Recurse -Force }
Copy-Item "$ProjectDir\frontend" $FeStage -Recurse -Force
[System.IO.File]::WriteAllText("$FeStage\config.js", "window.FOGVISION_API_URL = `"$BackendUrl`";`n")

$FeZip = Join-Path $env:TEMP "$AppName-frontend.zip"
if (Test-Path $FeZip) { Remove-Item $FeZip -Force }
Compress-Archive -Path "$FeStage\*" -DestinationPath $FeZip -Force

$dep = & $AWS amplify create-deployment --app-id $AmplifyAppId --branch-name main --region $Region --output json | ConvertFrom-Json
Invoke-RestMethod -Method Put -Uri $dep.zipUploadUrl -InFile $FeZip -ContentType "application/zip" | Out-Null
& $AWS amplify start-deployment --app-id $AmplifyAppId --branch-name main --job-id $dep.jobId --region $Region | Out-Null

while ($true) {
    Start-Sleep -Seconds 5
    $job = (& $AWS amplify get-job --app-id $AmplifyAppId --branch-name main --job-id $dep.jobId --region $Region --output json | ConvertFrom-Json).job.summary
    Write-Host "   Amplify deploy status: $($job.status)"
    if ($job.status -in @("SUCCEED","FAILED","CANCELLED")) {
        if ($job.status -ne "SUCCEED") { throw "Amplify deployment failed: $($job.status)" }
        break
    }
}

$FrontendUrl = "https://main.$AmplifyAppId.amplifyapp.com"
Write-Host ""
Write-Host "=== DEPLOYMENT COMPLETE ===" -ForegroundColor Green
Write-Host "Frontend (AWS Amplify HTTPS): $FrontendUrl"
Write-Host "Backend  (AWS Lambda HTTPS):  $BackendUrl"
