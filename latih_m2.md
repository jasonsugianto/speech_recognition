# M2 (wav2vec2 XLS-R Indonesia + CTC)

`latih_m2.py` melatih dan mengevaluasi sekaligus. Untuk setiap putaran, skrip:
1. menguji model asli tanpa pelatihan pada 16 rekaman uji → `m2_zeroshot*.csv`,
2. fine-tune dengan data latih putaran itu dan memilih epoch dengan CER validasi terendah,
3. menguji model terbaik pada 16 rekaman uji yang sama → `m2_finetune*.csv`.

Bobot model **tidak disimpan**. Yang dihasilkan hanya berkas CSV di `hasil/`; Latensi diukur di CPU Colab (`--eval-device cpu`, batch 1), jadi tidak sebanding
langsung dengan latensi M0/M1/M3 yang diukur di laptop.

Hasil yang sudah dicapai dengan panduan ini (80 rekaman uji): item F1 0,986, intent 98,8%, kalimat benar
93,8%, WER 11,7%, CER 2,5%, latensi p50/p95 1761/3113 ms (CPU Colab). Tanpa fine-tune: item F1 0,915,
kalimat benar 73,8%, WER 25,8%.

---

## Colab

### Sel 1. Cek GPU

```python
!nvidia-smi
```

### Sel 2. Repo dan paket

```python
!git clone https://github.com/jasonsugianto/speech-recognition.git /content/belanja
%cd /content/belanja
!pip install transformers soundfile
!python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
!python cek_processed.py
```

### Sel 3. Uji cepat (wajib, beberapa menit)

```python
!python latih_m2.py --uji-cepat
```

### Sel 4. Latih putaran 0–2

```python
!python latih_m2.py --folds 0 1 2
```

Keluaran: `hasil/m2_zeroshot_f0_1_2.csv` dan `hasil/m2_finetune_f0_1_2.csv` (48 rekaman uji).
Setiap epoch mencetak loss dan CER validasi;


```python
from google.colab import files
files.download("hasil/m2_zeroshot_f0_1_2.csv"); files.download("hasil/m2_finetune_f0_1_2.csv")
```

### Sel 5. Latih putaran 3–4

```python
!python latih_m2.py --folds 3 4
```

Keluaran: `hasil/m2_zeroshot_f3_4.csv` dan `hasil/m2_finetune_f3_4.csv` (32 rekaman uji).

### Sel 6. Gabung dan unduh

```python
!python gabung_hasil.py hasil/m2_zeroshot_f0_1_2.csv hasil/m2_zeroshot_f3_4.csv -o hasil/m2_zeroshot_full.csv
!python gabung_hasil.py hasil/m2_finetune_f0_1_2.csv hasil/m2_finetune_f3_4.csv -o hasil/m2_finetune_full.csv
!zip -j m2_hasil.zip hasil/m2_*.csv
from google.colab import files
files.download("m2_hasil.zip")
```