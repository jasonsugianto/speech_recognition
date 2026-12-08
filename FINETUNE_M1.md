# Fine-tune M1 (Zipformer streaming fonem)

Pelatihan dijalankan di Colab. Evaluasi dan pengukuran latensi dijalankan di laptop.

Hasil yang sudah dicapai dengan panduan ini (80 rekaman uji, laptop): item F1 0,966, intent 98,8%, kalimat benar 86,2%, latensi p50/p95 31/38 ms.

---

## Colab

### Sel 1. Cek versi
```python
!nvidia-smi
!python --version
import torch; print("torch", torch.__version__, "| CUDA", torch.version.cuda)
```
### Sel 2. torch 2.14.0 tanpa torchaudio
k2 dikompilasi untuk satu versi torch tertentu, dan wheel k2 terbaru tersedia untuk torch 2.14.0. torchaudio dilepas karena versi 2.14 tidak ada dan tidak dipakai.
```python
!pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
!pip uninstall -y torchaudio
```

### Sel 3. k2
Pilih wheel dari https://k2-fsa.github.io/k2/cuda.html yang namanya cocok dengan CUDA, torch, dan Python (`cuda13.0.torch2.14.0-cp313`).
```python
!pip install "k2==1.24.4.dev20261125+cuda13.0.torch2.14.0" -f https://k2-fsa.github.io/k2/cuda.html
import sys, torch, k2
print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.is_available())
```

### Sel 4. icefall, paket lain, dan repo
```python
!git clone https://github.com/k2-fsa/icefall /content/icefall
!pip install -r /content/icefall/requirements.txt
!pip install lhotse g2p_id_py onnx onnxruntime huggingface_hub soundfile
!pip show torch | grep Version
!git clone --branch feat/m2-wav2vec2-bilstm-ctc --single-branch https://github.com/jasonsugianto/speech_recognition.git /content/belanja
import os
os.environ["PYTHONPATH"] = "/content/icefall:" + os.environ.get("PYTHONPATH", "")
RESEP = "/content/icefall/egs/librispeech/ASR/pruned_transducer_stateless7_streaming"
EXP = "/content/belanja/exp_m1"
%cd /content/belanja
!python cek_processed.py
!python cek_fonem.py
```

### Sel 5. Unduh bobot PyTorch M1
```python
!python unduh_m1_pytorch.py
```
```python
PRE = "models/m1_pytorch/exp/pretrained.pt"
```

### Sel 6. Cek arsitektur
```python
!python latih_m1.py --resep $RESEP --pretrained $PRE --cek
```

### Sel 7. Uji cepat
```python
!python latih_m1.py --resep $RESEP --pretrained $PRE --exp-dir $EXP --uji-cepat
```
Harus selesai dengan `UJI CEPAT SELESAI tanpa error`, dan val loss bergerak. Hasilnya di `exp_m1_uji/`, jangan dipakai untuk laporan.

### Sel 8. Latih 5 putaran
```python
!python latih_m1.py --resep $RESEP --pretrained $PRE --exp-dir $EXP
```

### Sel 9. Ekspor, zip, unduh
```python
!python ekspor_m1.py --resep $RESEP --exp-dir $EXP
!cd models && zip -r /content/m1_ft.zip m1_ft -i "*.int8.onnx" "*tokens.txt" "*info.json"
!unzip -tq /content/m1_ft.zip && ls -la /content/m1_ft.zip
from google.colab import files
files.download("/content/m1_ft.zip")
```

---

## Laptop

### Ekstrak dan periksa
```powershell
cd E:\speech\belanja_asr
(Get-Item $HOME\Downloads\m1_ft.zip).Length
tar -tf $HOME\Downloads\m1_ft.zip
tar -xf $HOME\Downloads\m1_ft.zip -C models
Get-ChildItem -Recurse models\m1_ft -Filter *.onnx | Select-Object FullName
```

### Evaluasi dan latensi
Setiap putaran hanya diuji pada pembicara ujinya (dari `splits.json`):

| Putaran | Pembicara uji |
|---|---|
| fold0 | spk01 |
| fold1 | spk02 |
| fold2 | spk03 |
| fold3 | spk04 |
| fold4 | spk05 |


## Pengaturan yang bisa diubah

| Argumen | Bawaan |
|---|---|
| `--lr` | 0.004 |
| `--epochs` | 30 |
| `--batch` | 8 |
| `--folds` | semua |
| `--model-args` | kosong |
