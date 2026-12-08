# Web TrolleyTalk (Vite + sherpa-onnx WebAssembly + Vercel)

| Berkas | Isi | Disimpan di |
|---|---|---|
| `sherpa-onnx-asr.js` | API JavaScript sherpa-onnx | `web/public/sherpa/` (Git, Vercel) |
| `sherpa-onnx-wasm-main-asr.js` | Loader emscripten (berisi daftar isi `.data`) | `web/public/sherpa/` |
| `sherpa-onnx-wasm-main-asr.wasm` | sherpa-onnx + onnxruntime | `web/public/sherpa/` |
| `sherpa-onnx-wasm-main-asr.data` | encoder/decoder/joiner int8 + tokens (±127 MB) | Hugging Face (lebih dari batas 100 MB GitHub) |


Model yang dipakai: **fold2** (loss val terendah, 0,146). Folder `models/m1_ft/fold2/` ada di laptop dari hasil fine-tune sebelumnya.

---

## Dijalankan di Google Colab

**Sel 1. sherpa-onnx dan versi emscripten**
```python
REPO = "kalvaa/trolleytalk-m1"        # sama dengan langkah 1
!git clone --depth 1 https://github.com/k2-fsa/sherpa-onnx /content/sherpa-onnx
!cd /content/sherpa-onnx && git log --oneline -1 && ls build-wasm-simd-*.sh
import re, glob, pathlib, shutil
alur = "\n".join(pathlib.Path(p).read_text() for p in glob.glob("/content/sherpa-onnx/.github/workflows/*wasm*asr*.y*ml"))
v = re.findall(r"setup-emsdk[\s\S]{0,300}?version:\s*['\"]?([0-9]+\.[0-9]+\.[0-9]+)", alur)
EMSDK = v[0] if v else "4.0.23"
print("versi emsdk:", EMSDK, "(dari workflow sherpa-onnx)" if v else "(cadangan)")
```

**Sel 2. Pasang emscripten**
```python
!git clone --depth 1 https://github.com/emscripten-core/emsdk /content/emsdk
!cd /content/emsdk && ./emsdk install {EMSDK} && ./emsdk activate {EMSDK}
```

**Sel 3. Salin model M1 ke folder assets**
```python
from huggingface_hub import snapshot_download
src = pathlib.Path(snapshot_download(REPO, allow_patterns=["onnx/*"])) / "onnx"
A = pathlib.Path("/content/sherpa-onnx/wasm/asr/assets")
for bagian in ("encoder", "decoder", "joiner"):
    f = next(src.glob(f"{bagian}-*.int8.onnx")); shutil.copy(f, A / f"{bagian}.onnx"); print(f.name, "->", f"{bagian}.onnx")
shutil.copy(src / "tokens.txt", A / "tokens.txt")
!ls -la {A}
```

**Sel 4. Build (beberapa menit sampai ±30 menit)**
```python
!bash -c "source /content/emsdk/emsdk_env.sh && cd /content/sherpa-onnx && ./build-wasm-simd-asr.sh" > /content/build.log 2>&1; echo "exit $?"
!tail -25 /content/build.log
```

**Sel 5. Periksa hasil build**
```python
OUT = sorted(pathlib.Path("/content/sherpa-onnx").glob("build-wasm-simd-asr/**/sherpa-onnx-wasm-main-asr.data"))[0].parent
print(OUT); !ls -la {OUT}
api = (OUT / "sherpa-onnx-asr.js").read_text(); main = (OUT / "sherpa-onnx-wasm-main-asr.js").read_text()
for k in ["createOnlineRecognizer", "./encoder.onnx", "./tokens.txt", "getResult", "inputFinished"]:
    print(f"{k:24s}", k in api)
print("getPreloadedPackage     ", "getPreloadedPackage" in main)
print("SharedArrayBuffer       ", "SharedArrayBuffer" in main, "(harus False)")
```

**Sel 6. Unggah `.data` ke Hugging Face**
```python
from huggingface_hub import login, HfApi
login()
HfApi().upload_file(path_or_fileobj=str(OUT / "sherpa-onnx-wasm-main-asr.data"),
                    path_in_repo="wasm/sherpa-onnx-wasm-main-asr.data", repo_id=kalvaa/trolleytalk-m1,
                    commit_message="sherpa-onnx WASM data (M1 fold2)")
URL_DATA = f"https://huggingface.co/kalvaa/trolleytalk-m1/resolve/main/wasm/sherpa-onnx-wasm-main-asr.data"
print(URL_DATA)
```

**Sel 7. Unduh 3 berkas kecil**
```python
!cd {OUT} && zip -j /content/sherpa_web.zip sherpa-onnx-asr.js sherpa-onnx-wasm-main-asr.js sherpa-onnx-wasm-main-asr.wasm && ls -la /content/sherpa_web.zip
from google.colab import files; files.download("/content/sherpa_web.zip")
```

## Cara kerja di browser

1. Ketuk mikrofon pertama kali: `.data` diunduh dari Hugging Face, disimpan di Cache Storage browser, lalu sherpa-onnx WASM dimuat. Kunjungan berikutnya memuat model dari cache tanpa unduh ulang.
2. Audio mikrofon diturunkan ke 16 kHz dan dibagi per 100 ms. Ucapan dimulai setelah 200 ms suara di atas derau latar, dan diumpankan ke model selama orang bicara (streaming).
3. Setelah diam selama **jeda diam** (bawaan 700 ms, bisa diubah di Pengaturan), ucapan diakhiri seperti `run_m1_zipformer.py`: padding 0,4 detik, `inputFinished()`, dekode terakhir.
4. Fonem diproses oleh `web/src/nlu.js` (port `nlu_phoneme.parse_phonemes`), lalu perintah tambah/centang/hapus diterapkan ke daftar.
5. Daftar, riwayat, dan pengaturan disimpan di `localStorage`.

**Latensi** yang ditampilkan dihitung sejak potongan audio terakhir tiba sampai daftar diperbarui (dekode akhir + NLU), sama dengan cara ukur M1 di laptop ditambah NLU. Jeda diam tidak termasuk.

## Batasan

- Unduhan pertama ±127 MB. Mode privat/incognito tidak menyimpan cache, jadi model diunduh ulang setiap kali.
- Butuh browser dengan WebAssembly SIMD dan AudioWorklet (Chrome/Edge/Firefox/Safari versi baru).
- Deteksi awal/akhir ucapan memakai energi suara. Di tempat bising, naikkan jeda diam atau turunkan sensitivitas di Pengaturan.
- Hanya 50 barang di `nlu.py` yang dikenali; jumlah barang ("dua liter") tidak dibaca dari suara, tetapi bisa diisi manual di detail barang.

## Struktur `web/`

| Berkas | Isi |
|---|---|
| `index.html`, `src/style.css` | Halaman dan gaya (palet TrolleyTalk) |
| `src/main.js` | Tampilan: Beranda, Daftar, Riwayat, Pengaturan, detail barang, notifikasi |
| `src/asr.js` | Unduh + cache model, muat sherpa-onnx WASM |
| `src/voice.js` | Mikrofon, 16 kHz, deteksi awal/akhir ucapan, streaming ke model |
| `src/nlu.js` | NLU fonem (port dari Python) |
| `src/store.js` | Daftar belanja, riwayat, pengaturan (`localStorage`) |
| `src/catalog.js` | 50 barang, kategori, ikon |
| `public/pcm-worklet.js` | AudioWorklet pengambil audio |
| `public/nlu_patterns.json` | Dibuat `ekspor_nlu_web.py` |
| `public/sherpa/` | 3 berkas hasil build Colab |
| `scripts/cek_nlu.mjs` | Bandingkan NLU JavaScript dengan hasil Python |
