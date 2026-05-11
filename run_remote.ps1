$env:OLLAMA_URL = "http://localhost:11435/api/generate"
$env:OLLAMA_MODEL = "qwen2.5:14b"
Write-Host "OLLAMA_URL=$env:OLLAMA_URL"
python -u main.py --adversarial 2>&1 | Tee-Object -FilePath logs\adversarial.txt
