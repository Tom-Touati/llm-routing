@echo off
rem Router demo on the T4 test server. In the chat: ':mode scaled' / ':mode balanced' switch, ':compare' shows every mode, ':q' quits.
ssh -t -i "%USERPROFILE%\.ssh\tom_aws.pem" ubuntu@13.221.56.173 "cd ~/llm_routing && source .venv_demo/bin/activate && llm-router chat --max-resident 2 --threads 2"
