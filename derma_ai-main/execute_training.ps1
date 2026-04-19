$ErrorActionPreference = 'Stop'

$startTime = Get-Date
Write-Host "=== Started Training Process at $($startTime) ==="

Write-Host "Downloading Kaggle Datasets..."
& .\venv\Scripts\kaggle.exe datasets download -d nayanchaure/acne-dataset -p e:\dermai2\acne_raw --unzip
& .\venv\Scripts\kaggle.exe datasets download -d jessicali9530/celeba-dataset -p e:\dermai2\celeba_raw --unzip
& .\venv\Scripts\kaggle.exe datasets download -d kingabzpro/cosmetics-datasets -p e:\dermai2\cosmetics --unzip
& .\venv\Scripts\kaggle.exe datasets download -d nadyinky/sephora-products-and-skincare-reviews -p e:\dermai2\sephora --unzip

Write-Host "Converting Notebooks..."
# & .\venv\Scripts\jupyter.exe nbconvert --to python e:\dermai2\notebooks\01_train_skin_model.ipynb
# & .\venv\Scripts\jupyter.exe nbconvert --to python e:\dermai2\notebooks\02_build_ingredient_db.ipynb

(Get-Content e:\dermai2\notebooks\01_train_skin_model.py) -replace 'plt.show\(\)', '# plt.show()' | Set-Content e:\dermai2\notebooks\01_train_skin_model.py
if (Test-Path e:\dermai2\notebooks\02_build_ingredient_db.py) {
    (Get-Content e:\dermai2\notebooks\02_build_ingredient_db.py) -replace 'plt.show\(\)', '# plt.show()' | Set-Content e:\dermai2\notebooks\02_build_ingredient_db.py
}

Write-Host "Running 01_train_skin_model..."
& .\venv\Scripts\python.exe e:\dermai2\notebooks\01_train_skin_model.py

Write-Host "Running 02_build_ingredient_db..."
& .\venv\Scripts\python.exe e:\dermai2\notebooks\02_build_ingredient_db.py

Write-Host "Moving models..."
if (!(Test-Path "e:\dermai2\models")) {
    New-Item -ItemType Directory -Force -Path "e:\dermai2\models" | Out-Null
}
if (Test-Path "e:\dermai2\dermai_models") {
    Move-Item -Path "e:\dermai2\dermai_models\*" -Destination "e:\dermai2\models\" -Force
    Remove-Item -Path "e:\dermai2\dermai_models" -Recurse -Force
}
Write-Host "Training complete!"

$endTime = Get-Date
$duration = $endTime - $startTime
Write-Host "=== Finished Training Process at $($endTime) ==="
Write-Host "TOTAL TIME TAKEN: $($duration.Hours) hours, $($duration.Minutes) minutes, $($duration.Seconds) seconds."
