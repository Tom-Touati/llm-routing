# Try the demo on the research server (models and the demo environment are already installed there; CPU only).
# Usage (PowerShell):  & .\scripts\demo_on_server.ps1            interactive chat
#                      & .\scripts\demo_on_server.ps1 run        the sample-input file
param([string]$what = "chat", [string]$server = "ubuntu@3.223.127.190")
$key = Join-Path $HOME ".ssh\tom_aws.pem"
if ($what -eq "run") {
    $cmd = "cd ~/llm_routing && source .venv_demo/bin/activate && CUDA_VISIBLE_DEVICES= llm-router run samples/sample_inputs.txt --vs-basic --max-resident 2 --threads 4"
} else {
    $cmd = "cd ~/llm_routing && source .venv_demo/bin/activate && CUDA_VISIBLE_DEVICES= llm-router chat --max-resident 2 --threads 4"
}
ssh -t -i $key $server $cmd
